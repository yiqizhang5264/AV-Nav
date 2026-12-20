"""Frozen RGB-D diagnostic. No policy hook, model calls or navigation actions.

Compute station correspondence only on surfaces supported at separated
non-station positions. All observed free-space and raw conflict vetoes remain.
Labels are not inputs to score(). Read them only after freezing the result.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import ch4_assoc as base

MIN_BASELINE = .25 - 1e-5


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def extract(file, index=0):
    with np.load(file, allow_pickle=False) as a:
        if not a['valid'][index]:
            raise ValueError('missing measured surface')
        return dict(mask=a['masks'][index], **{k:a[k] for k in ('pose','axes','depth','f')})


def locations(poses, stations):
    """Retain at most one vote per independent XY location. No station origin."""
    groups = {}
    for step, xy in sorted(poses.items()):
        def gap(other):
            return np.linalg.norm(xy[:2]-other[:2])
        if any(gap(other)<MIN_BASELINE for other in stations):
            continue
        duplicate = next((k for k in groups if gap(poses[k])<1e-4),None)
        if duplicate is not None:
            groups[duplicate].append(step)
        elif all(gap(poses[k])>=MIN_BASELINE for k in groups):
            groups[step]=[step]
    return list(groups.values())


def evidence(points, view):
    """Only measured depths may support or dispute surface membership."""
    q = (points-view['pose']) @ view['axes']
    z = q[:,2]
    u,v = np.floor(q[:,:2]*float(view['f'])/np.maximum(z,.01)[:,None]+[320,240]).astype(int).T
    k = np.flatnonzero((z>.5)&(z<5)&(u>=0)&(u<640)&(v>=0)&(v<480))
    out = np.zeros(len(z),np.int8)
    d = view['depth'][v[k],u[k]]
    take = k[(d>.5)&(d<5)&(np.abs(z[k]-d)<=.08)]
    out[take] = np.where(view['mask'][v[take],u[take]],1,-1)
    return out


def core(points, groups):
    votes = np.zeros(len(points),np.int32)
    for group in groups:
        signals = np.asarray([evidence(points,v) for v in group])
        votes += (signals.max(axis=0)>0)&(signals.min(axis=0)>=0)
    return votes>=2


def cells(p):
    return np.rint(p/.05).astype(int)


def direction(a,b,groups,raw):
    # Reuse original nearest-depth-per-pixel projection. All target pixels
    # enabled solely to enumerate the denominator, never to choose the core.
    _,samples = base.direction(a,dict(b,mask=np.ones_like(b['mask'])))
    x,y,u,v = samples.T
    rays = np.column_stack(((x-319.5)/float(a['f']),(y-239.5)/float(a['f']),np.ones(len(x))))
    p = (rays*a['depth'][y,x,None]) @ a['axes'].T + a['pose']
    active = core(p,groups)
    hit = b['mask'][v,u]
    if len(p)!=raw['depth_matches'] or hit.sum()!=raw['mask_matches']:
        raise ValueError('frozen denominator mismatch')
    _,ids = np.unique(cells(p),axis=0,return_inverse=True)
    ids = ids.reshape(-1)
    cell_avg = float(np.mean(np.bincount(ids,weights=hit.astype(float))/np.bincount(ids))) if len(ids) else 0.
    ratio = float((hit&active).sum()/max(1,active.sum()))
    n = len(np.unique(ids[active&hit]))
    fraction = n/max(1,raw['source_voxels'])
    passed = (raw['status']!='conflict' and raw['free_ratio']<=.10 and
              n>=24 and fraction>=.05 and ratio>=.60)
    return dict(raw=raw['agreement'],equal_cell=cell_avg,core=ratio,passed=bool(passed),
                raw_rays=len(hit),core_rays=int(active.sum()),core_hits=int((active&hit).sum()),
                core_cells=n,source_coverage=fraction,raw_status=raw['status'],
                free=raw['free_ratio']), (samples,active,hit)


def score(views,groups):
    raw,_ = base.evaluate(views)
    stats = dict(original=raw['status'],selected=raw['status'],directions={})
    pair_data = {}
    if raw.get('reason')=='no_independent_baseline' or len(groups)<2:
        stats['core_only']='insufficient'
        return stats,pair_data
    edges = {}
    for i,j in itertools.combinations(views,2):
        passed = True
        for a,b in ((i,j),(j,i)):
            key = a+'__'+b
            d,pair_data[key] = direction(views[a],views[b],groups,raw['details'][key])
            stats['directions'][key]=d
            passed = passed and d['passed']
        edges[i,j] = 'pass' if passed else 'insufficient'
    stats['core_only'] = 'conflict' if raw['status']=='conflict' else base.decide(list(views),edges)
    if raw['status']=='insufficient' and stats['core_only']=='linked':
        stats['selected']='linked'
    return stats,pair_data


def frozen_inputs(args):
    log = read(args.check/'new.json')['log']
    req, = [e for e in log if e['event']=='review_request']
    meta, = [e for e in log if e['event']=='association']
    times = {v['station']:v['t'] for v in req['views']}
    events = list(map(json.loads,(args.run/'active/events.jsonl').read_bytes().splitlines()))
    start = max(v['t'] for v in events if v['event']=='trigger' and v['track']==req['track']
                and v['t']<=min(times.values()))
    pairs = {v['t']:v['info']['index'] for v in events if v['event']=='update' and start<v['t']<max(times.values())}
    trigger, = [v for v in events if v['event']=='trigger' and v['t']==start]
    pairs[start], = [idx for t,idx in trigger['lineage'] if t==start]
    poses = {v['t']:np.array(v['xy']) for v in events if v['event']=='obs'}
    clusters = locations({t:poses[t] for t in pairs},[poses[t] for t in times.values()])
    src = {v['t']:v['sha256'] for v in read(args.frames/'rebuild.json')['frames']}
    saved = {}
    def measure(t,index):
        fp = args.files/f't{t}.npz'
        saved[t]=digest(fp)
        if saved[t]!=src[t]:
            raise ValueError('replay mismatch')
        view=extract(fp,index)
        if np.linalg.norm(view['pose'][:2]-poses[t])>.001:
            raise ValueError('position mismatch')
        return view
    measured = {k:measure(t,0) for k,t in times.items()}
    history = [[measure(t,pairs[t]) for t in cluster] for cluster in clusters]
    out,samples = score(measured,history)
    for key,d in out['directions'].items():
        old_key = '__'.join('ABC'[meta['order'].index(k)] for k in key.split('__'))
        if d['raw']!=meta['evidence']['details'][old_key]['agreement']:
            raise ValueError('original score mismatch')
    return dict(groups=clusters,stations=times,sha256=saved,observed=out),samples,measured,history

def audit(path,out,samples,measured,history):
    """Read independent instance truth only for scoring and a negative control."""
    from scipy.ndimage import distance_transform_edt
    meta=read(path/'results.json')
    ids, bed = {},{}
    for name,t in out['stations'].items():
        b = meta['branches'][f't{t}']
        fp = path/'offline_instances'/f't{t}.npz'
        if not fp.exists():
            fp=path/f't{t}.npz'
        if digest(fp)!=b['instance_archive_sha256']:
            raise ValueError('wrong offline label archive')
        with np.load(fp,allow_pickle=False) as a:
            ids[name]=a['labels']
        bed[name]=np.isin(ids[name],[int(k) for k,v in b['visible_categories'].items() if v=='bed'])
    check={}
    for key,(uv,active,hit) in samples.items():
        a,b=key.split('__')
        x,y,u,v=uv.T
        correct=(ids[a][y,x]==meta['instance']) & (ids[b][v,u]==meta['instance'])
        def counts(mask):
            return [int(np.sum(mask&correct)),int(mask.sum())]
        check[key]=dict(original=counts(hit),core=counts(hit&active))
    out['posthoc_pair_purity']=check
    out['synthetic_mixtures']=[]
    for k,mask in bed.items():
        if mask.sum()>=24:
            result,_ = score({**measured,k:dict(measured[k],mask=mask)},history)
            out['controls']['oracle_bed_at_'+k]=brief(result)
            target=ids[k]==meta['instance']
            ranking=np.argsort(distance_transform_edt(~mask)[target],kind='stable')
            for frac in (.25,.50,.75,1.):
                mixed=mask.copy()
                mixed.flat[np.flatnonzero(target)[ranking[:int(len(ranking)*frac)]]]=True
                result,_=score({**measured,k:dict(measured[k],mask=mixed)},history)
                out['synthetic_mixtures'].append(dict(station=k,retained=frac,
                    bed_fraction=float(mask.sum()/mixed.sum()),**brief(result)))


def brief(row):
    return {k:v for k,v in row.items() if k!='directions'}


def run(args):
    out,samples,measured,history=frozen_inputs(args)
    controls=out['controls']={}
    a=measured['A']
    for name,change in [('empty',dict(mask=np.zeros_like(a['mask']))),
                        ('wrong_depth',dict(depth=measured['B']['depth'])),
                        ('yaw30',dict(axes=base.rotate(30)@a['axes'])),
                        ('duplicated_station',measured['B'])]+[
                        ('offset_'+str(r),dict(pose=a['pose']+r*a['axes'][:,0]))
                         for r in [-.50,-.25,.25,.50]]:
        controls[name]=brief(score(dict(measured,A=dict(a,**change)),history)[0])
    controls['one_location']=brief(score(measured,history[:1])[0])
    pos={k:base.frame(args.cap/(k+'.npz')) for k in 'ABC'}
    controls['independent_positive_no_history']=brief(score(pos,[])[0])
    controls['independent_wrong_mask_no_history']=brief(score(dict(pos,A=base.frame(args.cap/'A_alt.npz')),[])[0])
    audit(args.labels,out,samples,measured,history)
    out['source_sha256']=digest(Path(__file__))
    out['base_sha256']=digest(Path(base.__file__))
    with args.output.open('x',encoding='utf8') as fp:
        json.dump(out,fp,indent=2,allow_nan=False)
    print('groups',out['groups'])
    for key,d in out['observed']['directions'].items():
        print(key,*(round(d[k],4) for k in ('raw','equal_cell','core','source_coverage')),
              d['core_cells'],out['posthoc_pair_purity'][key])
    print(brief(out['observed']))
    for k,v in controls.items():
        print(k,v['original'],v['selected'])
    for d in out['synthetic_mixtures']:
        print('mixed',d['station'],d['retained'],round(d['bed_fraction'],3),d['original'],d['selected'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('run','frames','files','check','cap','labels','output'):
        parser.add_argument(key,type=Path)
    run(parser.parse_args())
