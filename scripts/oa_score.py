"""Score paired frozen predictions. All labels are offline, including the geometry proxy."""
from pathlib import Path
import argparse
import collections
import csv
import json
import math
import hashlib
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def wrap(a):
    return (a+180.)%360.-180.


def rot(axis, degrees):
    c,s=math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    r=np.eye(3)
    i,j=(axis+1)%3,(axis+2)%3
    r[i,i]=r[j,j]=c
    r[i,j]=-s
    r[j,i]=s
    return r


def orientation(a,e,r):
    return rot(0,r)@rot(1,e)@rot(2,-a)


def recenter(box):
    l,t,r,b=box
    f=320/math.tan(math.radians(39.5))
    q=np.array([1.,(319.5-(l+r)*.5)/f,(239.5-(t+b)*.5)/f])
    q/=np.linalg.norm(q)
    k=np.array([[0.,-q[1],-q[2]],[q[1],0,0],[q[2],0,0]])
    return np.eye(3)+k+k@k/(1+q[0])


def yaw(angles,pose,box=None):
    d=np.diag([-1,-1,1])@orientation(*angles)[:,0]
    if box is not None:
        d=recenter(box)@d
    d=rot(2,pose[0])@rot(1,-pose[1])@d
    if math.hypot(d[0],d[1]) < 1.e-7:
        return None
    return math.degrees(math.atan2(d[1],d[0]))


def rotation_error(a,b):
    c=(np.trace(orientation(*a)@orientation(*b).T)-1)/2
    return math.degrees(math.acos(np.clip(c,-1,1)))


def score(row,p):
    a=[p[k] for k in ('azi','ele','roll')]
    result=dict(azi=a[0],ele=a[1],roll=a[2],flag=p['flag'],defined=p['defined'])
    g=row['group']
    if g=='sun':
        error=abs(wrap(a[0]-row['label']))
        e3d=rotation_error(a,row['angles'])
        result.update(err=error,err3d=e3d,ok3d=e3d<=30,ok=error<=30)
    elif g=='coco':
        ix=int(((a[0]+22.5)%360)//45)
        result.update(ix=ix,ok=ix==row['label'] if row['label']!=8 else not p['defined'])
    else:
        z=yaw(a,row['pose'],row['box'])
        u=yaw(a,row['pose'])
        result.update(yaw=z,axis_yaw=u)
        if g in ['hm','review'] and row['target_pixels']>0:
            # Degenerate vertical predictions are failures, never silently removed.
            err=abs(wrap(z-row['label'])) if z is not None else 180.
            result.update(err=err,ok=err<=30,
                          axis_err=abs(wrap(u-row['label'])) if u is not None else 180.)
    return result


def percentiles(xs):
    return np.percentile(xs,[2.5,97.5]).tolist()


def paired(rows):
    n=len(rows)
    if n==0:
        return dict(n=0)
    s=dict(n=n)
    for model in ('v1','v2'):
        p=[r[model] for r in rows]
        s[model]=dict(ok=sum(int(x['ok']) for x in p),defined=sum(int(x['defined']) for x in p),
                      ok_defined=sum(int(x['ok'] and x['defined']) for x in p))
        for k in ['err','axis_err','err3d']:
            if k not in p[0]:
                continue
            a=np.array([x[k] for x in p])
            s[model][k]=dict(median=float(np.median(a)),mean=float(np.mean(a)),
                             within15=int((a<=15).sum()),within30=int((a<=30).sum()),
                             within45=int((a<=45).sum()),above90=int((a>90).sum()))
    s['only_v1']=sum(int(r['v1']['ok'] and not r['v2']['ok']) for r in rows)
    s['only_v2']=sum(int(r['v2']['ok'] and not r['v1']['ok']) for r in rows)
    s['both']=sum(int(r['v1']['ok'] and r['v2']['ok']) for r in rows)
    s['neither']=n-s['only_v1']-s['only_v2']-s['both']
    s['delta_pp']=100*(s['only_v2']-s['only_v1'])/n
    if rows[0]['group'] in ('sun','coco'):
        gen=np.random.default_rng(425)
        boots=np.zeros(5000)
        for cat in sorted({r['category'] for r in rows}):
            a=np.array([int(r['v2']['ok'])-int(r['v1']['ok']) for r in rows if r['category']==cat])
            boots+=gen.choice(a,size=(5000,len(a))).sum(axis=1)
        s['delta_pp_ci']=percentiles(boots*100/n)
    return s


def stress(rows):
    groups=collections.defaultdict(dict)
    for r in rows:
        groups[r['uid']][r['cut']]=r
    gen=np.random.default_rng(425)
    s=dict(n=len(groups))
    for model in ('v1','v2'):
        scores=[]
        for d in groups.values():
            a,b,c=[int(d[cut][model]['ok']) for cut in ('raw','left','right')]
            scores.append([a,b,c,a-(b+c)/2])
        s[model]=dict(mean_pct=(np.mean(scores,axis=0)*100).tolist())
    boots=np.zeros(5000)
    for cat in sorted({r['category'] for r in rows}):
        deltas=[sum((int(d[c]['v2']['ok'])-int(d[c]['v1']['ok']))/2
                    for c in ('left','right')) for d in groups.values() if d['raw']['category']==cat]
        boots+=gen.choice(deltas,size=(5000,len(deltas))).sum(axis=1)
    s['half_delta_pp_ci']=percentiles(boots*100/len(groups))
    return s


def summarize(rows):
    bygroup={g:[r for r in rows if r['group']==g] for g in ['sun','coco','hm','review','rotate']}
    out={}
    if bygroup['sun']:
        s=bygroup['sun']
        assert len(s)==1500 and len({x['image_id'] for x in s})==500
        out['stress']=stress(s)
        for cut in ['raw','left','right']:
            block=[r for r in s if r['cut']==cut]
            out['sun_'+cut]=paired(block)
            for cat in sorted({r['category'] for r in block}):
                out['sun_'+cut+'_'+cat]=paired([r for r in block if r['category']==cat])
    if bygroup['coco']:
        c=bygroup['coco']
        out['coco']=paired([r for r in c if r['label']!=8])
        for cat in sorted({r['category'] for r in c}):
            out['coco_'+cat]=paired([r for r in c if r['category']==cat])
    if bygroup['hm']:
        q=[r for r in bygroup['hm'] if r['target_pixels'] and r['unique']]
        assert len(q)==30
        out['hm']=paired(q)
        out['hm_cut']=paired([r for r in q if r['truncated']])
        out['hm_not_cut']=paired([r for r in q if not r['truncated']])
        out['hm_prefix']=paired([r for r in q if r['t']<=244])
        out['review']=paired(bygroup['review'])
        out['sensitivity']={}
        for model in ('v1','v2'):
            vals=np.array([r[model]['yaw'] if r[model]['yaw'] is not None else np.nan for r in q])
            out['sensitivity'][model]=[int((np.abs(wrap(vals-q[0]['label']-offset))<=30).sum())
                                       for offset in (-3,0,3)]
    if bygroup['rotate']:
        pairs=collections.defaultdict(dict)
        for r in bygroup['rotate']:
            pairs[r['pair']][r['side']]=r
        assert len(pairs)==13
        summary=[]
        for k,d in pairs.items():
            a,b=d['before'],d['after']
            r=dict(pair=k,uid=a['uid'],category=a['category'],sid=a['sid'],group='rotate')
            for model in ('v1','v2'):
                diff=lambda x,y:abs(wrap(x-y)) if None not in (x,y) else 180.
                err=diff(a[model]['yaw'],b[model]['yaw'])
                r[model]=dict(err=err,ok=err<=30,defined=a[model]['defined'] and b[model]['defined'],
                              axis_err=diff(a[model]['axis_yaw'],b[model]['axis_yaw']))
            summary.append(r)
        out['rotate']=paired(summary)
        out['turns']=summary
        scenes=sorted({r['uid'].split(':')[0] for r in summary})
        out['rotate_scenes']=dict(n=len(scenes))
        for model in ('v1','v2'):
            means=[float(np.mean([r[model]['err'] for r in summary if r['uid'].split(':')[0]==scene]))
                   for scene in scenes]
            out['rotate_scenes'][model]=dict(median=float(np.median(means)),mean=float(np.mean(means)))
    return out


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('v1')
    ap.add_argument('v2')
    ap.add_argument('out')
    a=ap.parse_args()
    dest=a.root/a.out
    dest.mkdir(exist_ok=False)
    preds={}
    runs={}
    for name,folder in [('v1',a.v1),('v2',a.v2)]:
        p=a.root/folder
        run=read(p/'run.json')
        assert run['model']==name and run['strict'] and h(p/'predictions.jsonl')==run['output_sha']
        preds[name]={v['id']:v for v in map(json.loads,(p/'predictions.jsonl').read_bytes().splitlines())}
        assert run['count']==len(preds[name])
        runs[name]={k:v for k,v in run.items() if k!='timing'}
    assert runs['v1']['input_sha']==runs['v2']['input_sha']
    labels={}
    imgs={}
    for name,hs in runs['v1']['input_sha'].items():
        folder=a.root/name
        assert h(folder/'images.json')==hs
        imgs.update(read(folder/'images.json'))
        labels.update(read(folder/'labels.json'))
    assert labels.keys()==imgs.keys()==preds['v1'].keys()==preds['v2'].keys()
    rows=[]
    for k,label in labels.items():
        row=dict(id=k,**label)
        for ver in ['v1','v2']:
            p=preds[ver][k]
            assert p['sha']==imgs[k]['sha']
            row[ver]=score(label,p)
        rows.append(row)
    result=summarize(rows)
    result['runs']=runs
    with (dest/'summary.json').open('x') as f:
        json.dump(result,f,indent=1,allow_nan=False)
    with (dest/'scored.jsonl').open('x') as f:
        for r in rows:
            f.write(json.dumps(r,allow_nan=False)+'\n')
    flat=[{**{k:v for k,v in r.items() if k not in ('v1','v2')},
           **{model+'_'+k:v for model in ('v1','v2') for k,v in r[model].items()}} for r in rows]
    with (dest/'per_image.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in flat for k in r)))
        w.writeheader()
        w.writerows(flat)
    for k in ('hm','hm_cut','hm_prefix','rotate','sun_raw','sun_left','sun_right','coco','coco_plant'):
        if k in result:
            x=result[k]
            print(k,x['n'],x['v1']['ok'],x['v2']['ok'],x['delta_pp'],x.get('delta_pp_ci'))


if __name__=='__main__':
    main()
