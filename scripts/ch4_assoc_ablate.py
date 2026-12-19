"""Post-hoc diagnostics. Never called by the policy or the reviewer."""
import sys,json,time
from pathlib import Path
import numpy as np
from ch4_assoc import frame,evaluate
from ch4_assoc_audit import histogram,digest


def seeds(folder,trace):
    audit=json.loads((folder/'eval09/results.json').read_bytes())
    rec=json.loads((trace/'trace.json').read_bytes())
    out={}
    for row in rec['rows']:
        k=row['station']
        if not k:continue
        p='t'+str(row['t'])
        b=audit['branches'][p]
        inst=folder/('eval09/offline_instances/'+p+'.npz')
        assert digest(inst)==b['instance_archive_sha256']
        with np.load(inst) as a:
            labels=a['labels']
        with np.load(folder/('cap09/'+k+'.npz')) as s:
            mask=s['mask']
            raw=s['raw_mask']
        with np.load(trace/('seeds_'+k+'.npz')) as d:
            u,v,r=d['u'],d['v'],d['residual']
        assert len(u)==row['depth_seeds'] and np.max(np.abs(r))<=.08
        hit=mask[v,u]
        assert hit.sum()==row['candidates'][0]['seed_hits']
        lab=labels[v,u]
        target=lab==audit['instance']
        def describe(valid):
            return dict(n=int(valid.sum()),target=int(target[valid].sum()),
                        histogram=histogram(lab[valid],b['visible_categories']))
        n,d=describe(hit),describe(~hit)
        print(k,'hit',n['n'],n['target'],'miss',d['n'],d['target'],d['histogram'][:4])
        out[k]=dict(t=row['t'],hit=n,miss=d,removed_by_cleaning=describe(~hit&raw[v,u]),
                    tight_depth_misses=describe(~hit&(np.abs(r)<=.02)),
                    raw_mask_hit_rate=float(raw[v,u].mean()),
                    unique_pixel_hit_rate=float(mask.ravel()[np.unique(v*640+u)].mean()))
    return out


def ablate(folder,case):
    vf=folder/('cap'+case)
    v={s:frame(vf/(s+'.npz')) for s in 'ABC'}
    alt=frame(vf/'A_alt.npz')
    out={}
    for name,view,tau in [('no_depth',v,10.),('no_depth_alt',dict(v,A=alt),10.),
                          ('ordinary',v,.08),('alt',dict(v,A=alt),.08)]:
        start=time.perf_counter()
        result,_=evaluate(view,tau)
        result['seconds']=time.perf_counter()-start
        print(case,name,result['status'],[round(d['agreement'],3) for d in result['details'].values()])
        out[name]=result
    return out


if __name__=='__main__':
    folder,trace,dest=map(Path,sys.argv[1:])
    data=dict(seeds=seeds(folder,trace),ablations={i:ablate(folder,i) for i in ('09','05')})
    with dest.open('x') as f:json.dump(data,f,indent=1,allow_nan=False)
