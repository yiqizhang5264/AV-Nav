"""Exploratory robustness check after the fixed-matcher sensitivity run."""
import json,sys
from pathlib import Path
import numpy as np
from ch4_assoc import evaluate,frame,rotate


def run(root,case):
    guard=(.01,.25)
    folder=root/('cap'+case)
    v={s:frame(folder/(s+'.npz')) for s in 'ABC'}
    a=v['A']
    old=json.loads((root/'sensitivity.json').read_bytes())[case]['trials']
    summary=json.loads((root/('geometry'+case)/'summary.json').read_bytes())
    y,x=np.indices(a['mask'].shape)
    controls=dict(ordinary=a,manual_sam=frame(folder/'A_alt.npz'),
                  manual_roi=dict(a,mask=(x>=3)&(x<245)&(y>=10)&(y<175)),
                  yaw30=dict(a,axes=rotate(30)@a['axes']),wrong_depth=dict(a,depth=v['B']['depth']),
                  empty=dict(a,mask=np.zeros_like(a['mask'])))
    for dx in (-.50,-.25,.25,.50):
        controls['shift_'+str(dx)]=dict(a,pose=a['pose']+dx*a['axes'][:,0])
    out={}
    for s,frame_a in controls.items():
        test,pairs=evaluate(dict(v,A=frame_a),guard=guard)
        if s=='ordinary':
            with np.load(root/('geometry'+case)/'samples.npz') as saved:
                assert all(np.array_equal(saved[k],p) for k,p in pairs.items())
        out[s]=dict(base=summary[s]['status'],new=test)
    for row in old:
        d=row['amount']
        kw=dict(axes=rotate(d)@a['axes']) if row['axis']=='yaw_deg' else dict(pose=a['pose']+d*a['axes'][:,0])
        test=evaluate(dict(v,A=dict(a,**kw)),guard=guard)[0]
        out[row['axis']+str(d)]=dict(base=row['status'],new=test)
    print(case,[(k,r['base'],r['new']['status']) for k,r in out.items() if r['base']!=r['new']['status']],flush=True)
    return dict(guard=guard,results=out)


if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:])
    if dest.exists():raise FileExistsError(dest)
    data={k:run(root,k) for k in ('09','05')}
    with dest.open('x') as f:json.dump(data,f,indent=1,allow_nan=False)
