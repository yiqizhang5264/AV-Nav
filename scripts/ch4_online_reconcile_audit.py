"""Offline only. Check causal prefix and audit goal point provenance at native handback."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import numpy as np
from ch4_assoc_env import check,load,save,digest,sha


def rows(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def semantic_support(before,after,archive,stamps,cloud,goals):
    # Native map uses integer principal point, forward-left-up. Only measured surfaces
    # at equal depth can vote. The horizontal goal is tied back to its actual 3-D point.
    classes=[]
    for step in stamps:
        frame=before[step]
        check(before[step]['pre']==after[step]['pre'],'semantic reference not aligned')
        folder=archive/'offline_instances'
        row=load(archive/'results.json')['branches']['t'+str(step)]
        check(row['rgb_hash']==frame['pre']['rgb'],'reference hash')
        file=folder/f't{step}.npz'
        check(digest(file)==row['instance_archive_sha256'],'reference labels')
        x=np.load(file)
        pose=row['actual']
        h,p=np.radians([pose['yaw_deg'],pose['pitch_deg']])
        cs,sn=np.cos(h),np.sin(h)
        a,b=np.cos(p),np.sin(p)
        rot=np.array([[cs*a,sn*a,b],[sn,-cs,0],[cs*b,sn*b,-a]])
        d,r,v=((cloud[:,:3]-np.array([*pose['xy'],.88]))@rot.T).T
        f=320/math.tan(math.radians(39.5))
        i,j=[np.rint(center+f*val/np.maximum(d,.01)).astype(int) for center,val in [(240,v),(320,r)]]
        ix=np.where((d>.5)&(d<5)&(i>=0)&(i<480)&(j>=0)&(j<640))[0]
        depth=x['depth'][i[ix],j[ix]]
        good=ix[np.abs(depth-d[ix])<=.03]
        labels=np.full(len(cloud),-1,dtype=int)
        labels[good]=x['labels'][i[good],j[good]]
        classes.append(labels)
    labels=np.vstack(classes)
    top=labels.max(axis=0)
    disagree=np.any((labels>=0)&(labels!=top),axis=0)
    top[disagree]=-2
    report=dict(n=len(cloud),per_id=dict(Counter(map(str,top))),goals={})
    for key,xy in goals.items():
        error=np.linalg.norm(cloud[:,:2]-xy,axis=1)
        k=error.argmin()
        report['goals'][key]=dict(distance=float(error[k]),xyz=cloud[k,:3],
                                  label=int(top[k]),votes=labels[:,k])
    return report


def audit(base,new,chat,archive,out,*extra_services):
    a,b=[rows(root/'prefix.jsonl') for root in (base,new)]
    events=rows(new/'active/events.jsonl')
    checks=[x for x in events if x['event']=='switched']
    report=dict(original=digest(base/'prefix.jsonl'),observed=digest(new/'prefix.jsonl'),
                next_action_difference=next((x['t'] for x,y in zip(a,b) if x['action']!=y['action']),None),
                next_input_difference=next((x['t'] for x,y in zip(a,b) if x['pre']!=y['pre']),None),
                lengths=[len(a),len(b)],counts=dict(Counter(x['event'] for x in events)),
                switches=checks)
    calls=[]
    for p in (file for svc in (chat,*extra_services) for file in sorted(svc.glob('call_*.json'))):
        row=load(p)
        if row['cache_hit']:
            prev=row['cache_sources'][0]
            q=Path(prev['file'])
            check(digest(q)==prev['sha256'],'upstream receipt changed')
            record=load(q)
            check(row['request_sha']==record['request_sha'] and row['reply']==record['reply'],'receipt drift')
        calls.append([row['request_sha'],row['cache_hit'],row['kind']])
    report['receipts']=calls
    report['services']=[str(svc) for svc in (chat,*extra_services)]
    old_draws,new_draws=[rows(r/'draws.jsonl') for r in (base,new)]
    def comparison(l):
        return [(r['t'],r['request'],r['seed'],r['answer_sha256']) for r in l]
    report['native_prefix_equal']=comparison(old_draws)==comparison(new_draws[:len(old_draws)])
    if checks:
        x=checks[0]
        trace=next(v['detail'] for v in events if v['event']=='contradiction' and v['t']==x['t_evidence'])
        stamps=sorted(set(trace[k] for k in ('neg_t','pos_t','t')))
        report['support_frames']=stamps
        arrays=np.load(new/'active'/f"switch_{x['t']}.npz")
        for name in ('cloud','keep'):
            report[name]=semantic_support(a,b,archive,stamps,arrays[name],dict(old=x['old'],new=x['new']))
    if (new/'executed.json').is_file():
        actual=load(new/'executed.json')
        check(sha(bytes(x['action'] for x in b))==actual['executed_sha256'],'actions')
        report['terminal']=actual['metrics']
    save(out,report)
    print('delta steps',report['next_action_difference'],report['next_input_difference'],'switches',checks)


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
