"""Observe actual frontier inputs, draws and committed targets. No new samples or action overrides."""
import hashlib
import inspect
import json
from pathlib import Path
import random
import numpy as np

SA_SHA='de3c95763d47e489337032b8de31333ac09a733dfab9c4b00647aa7ce48f53a9'
ITM_SHA='4f12ea61bd85ddc61bbf083a7a930c7d3f911f6177667a2074e1489cc52ac605'


class RandomTee:
    def __init__(self,source,tape):
        self.source,self.tape=source,tape

    def random(self,*args,**kwargs):
        # Hold the original arrays until infer() returns. Do not call the generator twice.
        x=self.source.random(*args,**kwargs)
        self.tape.append(x)
        return x

    def __getattr__(self,name):
        return getattr(self.source,name)


class ModuleTee:
    def __init__(self,cp,tape):
        self.cp=cp
        self.random=RandomTee(cp.random,tape)

    def __getattr__(self,name):
        return getattr(self.cp,name)


def host(a):
    if hasattr(a,'detach'):
        a=a.detach().cpu().numpy()
    return np.array(a,copy=True)


def patch(folder,cls,sa):
    choose=cls._get_max_information_gain
    infer=sa.SA.infer
    run=sa.SA_ALGORITHM.run
    pending=[]

    def result(self,*args,**kw):
        f,path=run(self,*args,**kw)
        if pending:
            pending[-1].update(path=host(path),cost=host(f))
        return f,path

    def trace(self,waypoints,probs,*args,**kw):
        if not pending:
            return infer(self,waypoints,probs,*args,**kw)
        rec=pending[-1]
        rec.update(pts=host(waypoints),vals=host(probs),py=np.asarray(random.getstate()[1],dtype=np.uint64))
        cp=sa.cp
        tape=[]
        sa.cp=ModuleTee(cp,tape)
        try:
            out=infer(self,waypoints,probs,*args,**kw)
        finally:
            sa.cp=cp
        rec.update(uniforms=np.stack([cp.asnumpy(x) for x in tape]),dist=cp.asnumpy(self.sa.env.dist_matrix),
                   order=host(out['sorted_pts']))
        return out

    def selection(self,observation,frontiers):
        t=int(self._num_steps)
        rec=dict(t=t,raw=host(frontiers),last=host(self._last_frontier),goal=host(self._last_goal),
                 count=int(self._last_point_num),stuck=int(self.stuck_count))
        pending.append(rec)
        try:
            out=choose(self,observation,frontiers)
        finally:
            pending.pop()
        best,score,info=out
        rec.update(chosen=host(best),score=host(score),count_after=int(self._last_point_num),
                   stuck_after=int(self.stuck_count),block_after=len(self.infeasible_frontiers))
        parts=[[float(x) for x in info[tuple(p)][:4]] for p in rec['pts'][1:]]
        rec['best_components']=np.asarray(parts)
        # The inputs to SA use a vstack with the actual starting coordinates.
        # A duplicate call at a given step is kept as a distinct trace.
        path=folder/('%04d.npz'%t)
        i=0
        while path.exists():
            i+=1
            path=folder/('%04d_%d.npz'%(t,i))
        with path.open('xb') as f:
            np.savez(f,**{k:np.asarray(v,dtype=float) if np.asarray(v).dtype.hasobject else v for k,v in rec.items()})
        return out

    cls._get_max_information_gain=selection
    sa.SA.infer=trace
    sa.SA_ALGORITHM.run=result


def install(dst):
    from vlfm.policy import itm_policy as itm
    from vlfm.planner import SA_inte as sa
    sources={}
    for module,want in [(itm,ITM_SHA),(sa,SA_SHA)]:
        f=Path(inspect.getsourcefile(module))
        digest=hashlib.sha256(f.read_bytes()).hexdigest()
        if digest!=want:
            raise RuntimeError('changed planner '+str(f))
        sources[str(f)]=digest
    folder=dst/'sa'
    folder.mkdir()
    (folder/'sources.json').write_text(json.dumps(sources))
    patch(folder,itm.BaseITMPolicy,sa)
