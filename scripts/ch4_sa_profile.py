"""Paired, read-only comparison up to the first distinct action, including that decision."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse
import json
from pathlib import Path
import numpy as np
import ch4_sa_cross as sa


def equal(a,b,k):
    return bool(np.array_equal(a[k],b[k]))


def compare_step(a,b,t):
    x,y = sa.snapshot(a,t),sa.snapshot(b,t)
    same = {k:equal(x,y,k) for k in ['pts','vals','py','uniforms','path','last','goal','count','stuck','chosen']}
    xy = [dict(zip(map(tuple,s['pts'][1:]),s['best_components'])) for s in (x,y)]
    same['frontiers'] = xy[0].keys()==xy[1].keys()
    same['origin'] = bool(np.array_equal(x['pts'][0],y['pts'][0]))
    same['route_xy'] = bool(np.array_equal(x['pts'][x['path']],y['pts'][y['path']]))
    pair = [sa.choose(s['pts'],s['path'],s) for s in (x,y)]
    for item,s in zip(pair,(x,y)):
        sa.check(np.array_equal(item['xy'],s['chosen']),'selection mismatch')
    diff = None
    if same['frontiers']:
        diff = np.abs([xy[0][p]-xy[1][p] for p in xy[0]]).max(0).tolist()
        for i,k in enumerate(['gain','explore','semantic','yaw']):
            same[k]=diff[i]==0
    return dict(t=t,equal=same,max_delta=diff,choices=pair,size=[len(xx) for xx in xy])


def profile(a,b):
    pa,pb=sa.prefixes(a),sa.prefixes(b)
    sa.check(pa and pb,'empty trace')
    stop=min(len(pa),len(pb))
    first=next((i for i in range(stop) if pa[i]['action']!=pb[i]['action']),None)
    end=stop if first is None else first+1
    pre=next((i for i in range(end) if pa[i]['pre']!=pb[i]['pre']),None)
    common,unpaired,errors=[],[],[]
    for t in range(end):
        exists=[(r/'sa'/('%04d.npz'%t)).is_file() for r in (a,b)]
        if not any(exists):
            continue
        if not all(exists):
            unpaired.append([t,exists])
            continue
        try:
            common.append(compare_step(a,b,t))
        except Exception as exc:
            errors.append([t,str(exc)])
    diff={}
    for row in common:
        for key,same in row['equal'].items():
            if not same:
                diff.setdefault(key,row['t'])
    return dict(runs=[str(a),str(b)],first_action_diff=first,first_observation_diff_in_prefix=pre,
        prefix_end_exclusive=end,first_mismatch=diff,unpaired=unpaired,errors=errors,common=common)


def split_effects(a,b,t):
    """Separate reordering at input from changes in numeric gains at the same coordinates."""
    mod=sa.load_source(a)
    ss=[sa.snapshot(folder,t) for folder in (a,b)]
    checks=sa.compare(dict(zip(sa.ARMS,ss)),mod)
    sa.check(checks['status']=='verified','tape verification failed or incompatible coordinate set')
    equal=checks['equal']
    results=[]
    for i,pos in enumerate(ss):
        for j,values in enumerate(ss):
            by_xy=dict(zip(map(tuple,values['pts'][1:]),values['vals'][1:]))
            gains=np.array([0]+[by_xy[tuple(p)] for p in pos['pts'][1:]],dtype=values['vals'].dtype)
            dist=mod.build_distance_matrix(pos['pts'],gains,ignore_rot=True)
            for k,randoms in enumerate(ss):
                path=sa.replay(mod,dist,randoms['py'],randoms['uniforms'])
                choice=[sa.choose(pos['pts'],path,s) for s in ss]
                results.append(dict(order=i,gain=j,streams=k,first=pos['pts'][path[1]].tolist(),choices=choice))
    return dict(equal=equal,cells=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('a',type=Path)
    p.add_argument('b',type=Path)
    p.add_argument('--split',type=int)
    opt=p.parse_args()
    result=profile(opt.a,opt.b) if opt.split is None else split_effects(opt.a,opt.b,opt.split)
    print(json.dumps(result,allow_nan=False))
