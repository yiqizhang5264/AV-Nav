"""Fixed association thresholds. Measure pose sensitivity and evaluate the effect of depth filtering."""
import json,sys
import numpy as np
from pathlib import Path
from ch4_assoc import frame,evaluate,rotate
from ch4_assoc_audit import digest


def run(root,case):
    v={s:frame(root/('cap'+case)/(s+'.npz')) for s in 'ABC'}
    a=v['A']
    trials=[]
    for axis,gaps in [('yaw_deg',[.25,.5,1.,2.,5.]),('lateral_m',[.005,.01,.02,.03,.05])]:
        for x in gaps:
            row=[]
            for sign in [-1,1]:
                change=dict(axes=rotate(sign*x)@a['axes']) if axis=='yaw_deg' else dict(pose=a['pose']+sign*x*a['axes'][:,0])
                test=evaluate(dict(v,A=dict(a,**change)))[0]
                trials.append(dict(axis=axis,amount=sign*x,edges=test['edges'],status=test['status']))
                row.append(test['status'])
            print(case,axis,x,row,flush=True)
    # Offline only. Both variants use the same masks, source depth, pose and target z-buffer.
    folder=root/('eval'+case)
    meta=json.loads((folder/'results.json').read_bytes())
    labels={}
    for s,t in zip('ABC',[224,244,257]):
        key='t'+str(t)
        path=folder/'offline_instances'/(key+'.npz')
        assert digest(path)==meta['branches'][key]['instance_archive_sha256']
        with np.load(path,allow_pickle=False) as z:
            labels[s]=z['labels']
    metrics={}
    for arm,d in [('without_residual',10.),('with_residual',.08)]:
        result,samples=evaluate(v,d)
        rows={}
        for key,p in samples.items():
            i,j=key.split('__')
            x,y,u,w=p.T
            both=(labels[i][y,x]==meta['instance'])&(labels[j][w,u]==meta['instance'])
            right=sum((labels[i][y,x]==labels[j][w,u]) & (labels[i][y,x]!=0))
            rows[key]=dict(pairs=len(p),strict=int(both.sum()),equal_id=int(right))
        total={k:sum(r[k] for r in rows.values()) for k in ('pairs','strict','equal_id')}
        print(case,arm,total,flush=True)
        metrics[arm]=dict(status=result['status'],total=total,directions=rows)
    return dict(trials=trials,metrics=metrics)


if __name__=='__main__':
    root,out=map(Path,sys.argv[1:])
    if out.exists():raise FileExistsError(out)
    results={k:run(root,k) for k in ('09','05')}
    with out.open('x') as f:json.dump(results,f,indent=1,allow_nan=False)
