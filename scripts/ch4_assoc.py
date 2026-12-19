"""Geometry-only test of an already designated round, with independent per-view masks.
No semantic annotations, UID, category, or review answers enter the decision.
"""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np


def frame(file):
    with np.load(file,allow_pickle=False) as a:
        return {k:a[k] for k in ('pose','axes','depth','mask','f')}


def photo_cloud(view):
    d=view['depth']
    j,i=np.nonzero(view['mask'] & np.isfinite(d) & (d>.5)&(d<5))
    f=float(view['f'])
    rays=np.column_stack(((i-319.5)/f,(j-239.5)/f,np.ones(len(i))))
    return (rays*d[j,i,None])@view['axes'].T+view['pose'], i,j


def direction(a,b,tau=.08,*,guard=None):
    # Keep the closest projected point at each destination pixel.
    p,x,y=photo_cloud(a)
    q=(p-b['pose'])@b['axes']
    z=q[:,2]
    f=float(b['f'])
    u=np.floor(320+f*q[:,0]/np.maximum(z,.01)).astype(int)
    v=np.floor(240+f*q[:,1]/np.maximum(z,.01)).astype(int)
    inside=np.flatnonzero((z>.5)&(z<5)&(u>=0)&(u<640)&(v>=0)&(v<480))
    pixels=v[inside]*640+u[inside]
    k=inside[np.lexsort((z[inside],pixels))]
    if len(k):
        k=k[np.r_[True,np.diff(v[k]*640+u[k])!=0]]
    observed=b['depth'][v[k],u[k]]
    good=np.isfinite(observed)&(observed>.5)&(observed<5)
    delta=z[k]-observed
    agree=good&(np.abs(delta)<=tau)
    behind=good&(delta>tau)
    conflict=good&(delta < -tau)
    ambiguous=0
    if guard is not None:
        # With bounded registration uncertainty, require free space along every nearby
        # measured ray for a veto. No nearby pixel can create a positive match.
        from scipy.ndimage import minimum_filter
        metres,degrees=guard
        d=b['depth']
        known=np.where(np.isfinite(d)&(d>.5)&(d<5),d,0.)
        selected=np.flatnonzero(conflict)
        radius=np.ceil(f*(metres/z[k[selected]]+np.tan(np.deg2rad(degrees)))).astype(int)
        for r in np.unique(radius):
            indices=selected[radius==r]
            nearest=minimum_filter(known,size=2*r+1,mode='constant',cval=0.)
            l=k[indices]
            uncertain=nearest[v[l],u[l]]<=z[l]+tau
            conflict[indices[uncertain]]=False
            ambiguous+=int(uncertain.sum())
    hit=agree&b['mask'][v[k],u[k]]
    h=k[hit]
    def cells(t):
        return len(np.unique(np.rint(t/.05).astype(int),axis=0))
    ns=cells(p)
    both=cells(p[h])
    ratio=float(hit.sum()/max(1,agree.sum()))
    fraction=both/max(ns,1)
    # Coverage and a conflict check prevent tiny coincidental matches winning.
    free=float(conflict.sum()/max(1,(conflict|agree).sum()))
    contradiction=(cells(p[k[conflict]])>=24 and free>.10) or (cells(p[k[agree]])>=24 and ratio<.4)
    enough=both>=24 and fraction>=.05
    status='conflict' if contradiction else ('pass' if enough and ratio>=.60 and free<=.10 else 'insufficient')
    uv=np.column_stack([x[h],y[h],u[h],v[h]]).astype(np.int16)
    info=dict(source_pixels=len(p),source_voxels=ns,inside=len(inside),unique_rays=len(k),
              unknown=int((~good).sum()),behind=int(behind.sum()),free=int(conflict.sum()),
              depth_matches=int(agree.sum()),mask_matches=len(h),matched_voxels=both,
              support=fraction,agreement=ratio,free_ratio=free,status=status)
    if guard is not None:info['ambiguous']=ambiguous
    return info,uv


def decide(channels,edges):
    if len(channels)<2:return 'insufficient'
    group={channels[0]}
    for _ in channels:
        for (a,b),vote in edges.items():
            if vote=='conflict':return 'conflict'
            if vote=='pass' and (a in group or b in group):
                group.update([a,b])
    return 'linked' if group==set(channels) else 'insufficient'


def evaluate(views,tau=.08,*,guard=None):
    details={}
    edges={}
    samples={}
    for a,b in combinations(views,2):
        if np.linalg.norm(views[a]['pose']-views[b]['pose'])<.25-1e-5:
            return dict(status='insufficient',reason='no_independent_baseline'),{}
        votes=[]
        for src,dst in ((a,b),(b,a)):
            key=src+'__'+dst
            details[key],samples[key]=direction(views[src],views[dst],tau,guard=guard)
            votes.append(details[key]['status'])
        edges[a,b]='conflict' if 'conflict' in votes else ('pass' if votes==['pass','pass'] else 'insufficient')
    return dict(status=decide(list(views),edges),edges={a+'__'+b:v for (a,b),v in edges.items()},
                details=details,tau_m=tau),samples


def run(folder,output):
    output.mkdir(exist_ok=False)
    views={s:frame(folder/(s+'.npz')) for s in 'ABC'}
    primary,samples=evaluate(views)
    results={'ordinary':primary}
    alt=frame(folder/'A_alt.npz')
    results['manual_sam'],neg=evaluate(dict(A_alt=alt,B=views['B'],C=views['C']))
    samples.update(neg)
    np.savez_compressed(output/'samples.npz',**samples)
    a=views['A']
    # Unsegmented RGB-selected distractor is a separate negative test only.
    y,x=np.indices(a['mask'].shape)
    controls={'manual_roi':dict(mask=(x>=3)&(x<245)&(y>=10)&(y<175)),
              'wrong_depth':dict(depth=views['B']['depth']),
              'yaw30':dict(axes=rotate(30)@a['axes']),
              'empty':dict(mask=np.zeros_like(a['mask']))}
    for shift in (-.50,-.25,-.05,.05,.25,.50):
        controls['shift_'+str(shift)]=dict(pose=a['pose']+shift*a['axes'][:,0])
    for name,kw in controls.items():
        results[name]=evaluate(dict(views,A=dict(a,**kw)))[0]
    for d in (.04,.12):
        results['tau_'+str(d)]=evaluate(views,tau=d)[0]
    (output/'summary.json').write_text(json.dumps(results,indent=1,allow_nan=False))
    for k,r in results.items(): print(k,r['status'],list(r['edges'].values()))
    for k,r in primary['details'].items():
        print(k,r['matched_voxels'],round(r['support'],3),round(r['agreement'],3),round(r['free_ratio'],3))


def rotate(deg):
    a=np.radians(deg)
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
