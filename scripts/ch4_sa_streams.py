"""Same measured decision, different recorded or synthetic random tapes. Not navigation outcomes."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import ch4_sa_cross as sa


def solve(mod,s,py,uniforms):
    history=[]
    best=mod.SA_ALGORITHM.best_multi
    def capture(self):
        value,index=best(self)
        history.append((float(value),list(self.paths[index])))
        return value,index
    mod.SA_ALGORITHM.best_multi=capture
    try:
        route=sa.replay(mod,s['dist'],py,uniforms)
    finally:
        mod.SA_ALGORITHM.best_multi=best
    sa.check(len(history)==21 and route==history[-1][1],'history mismatch')
    f,path=min(history,key=lambda item:item[0])
    def decision(p):
        chosen=sa.choose(s['pts'],p,s)
        idx=next(i for i in p[1:] if s['pts'][i].tolist()==chosen['xy'])
        return dict(idx=idx,first=p[1],rank=chosen['previous_rank'],cost=sa.cost(s['dist'],p),route=p)
    return dict(final=decision(route),best_seen=decision(path))


def experiment(run,t,count):
    mod=sa.load_source(run)
    s=sa.snapshot(run,t)
    recorded=solve(mod,s,s['py'],s['uniforms'])
    sa.check(np.array_equal(recorded['final']['route'],s['path']) and
             np.array_equal(s['pts'][recorded['final']['idx']],s['chosen']) and
             np.isclose(recorded['final']['cost'],s['cost']),'replay mismatch')
    exact=sa.optimum(s['dist'],s['pts'])
    if exact['status']=='exact':
        exact['after_rule']=sa.choose(s['pts'],exact['path'],s)
    out=dict(run=str(run),step=t,coords=s['pts'].tolist(),gains=s['vals'].tolist(),
             snap_sha=s['sha256'],solver_sha=sa.PIN,recorded=recorded,exact=exact,axes={})
    def trial(label,streams):
        outcomes=[dict(seed=j,**solve(mod,s,p,u)) for j,p,u in streams]
        summary={k:dict(Counter(x[k]['idx'] for x in outcomes)) for k in ['final','best_seen']}
        if exact['status']=='exact':
            for k in ['final','best_seen']:
                summary[k+'_optimal']=sum(abs(x[k]['cost']-exact['cost'])<1e-8 for x in outcomes)
        out['axes'][label]=dict(n=len(outcomes),summary=summary,trials=outcomes)
        print(t,label,summary,flush=True)
    # Pick earlier RNG states without looking at their outcomes. Draws are taken from
    # independent calls, but they need not be statistically independent observations.
    def archived():
        for f in sorted((run/'sa').glob('[0-9][0-9][0-9][0-9].npz')):
            j=int(f.stem)
            if j>=t:continue
            with np.load(f,allow_pickle=False) as z:
                yield j,z['py'],z['uniforms']
    trial('archived_pairs',archived())
    for py,cp in [(True,False),(False,True),(True,True)]:
        trial(('python' if py else '')+('_' if py and cp else '')+('uniforms' if cp else ''),
              ((j,random.Random(j).getstate()[1] if py else s['py'],
               np.random.default_rng(j).random((20,400)) if cp else s['uniforms']) for j in range(count)))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('step',type=int)
    p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=100)
    a=p.parse_args()
    sa.check(0<a.count<=256 and not a.output.exists(),'invalid count or output exists')
    out=experiment(a.run,a.step,a.count)
    with a.output.open('x') as f:
        json.dump(out,f,allow_nan=False)
