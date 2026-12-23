"""Compare two completed trials without interpreting success as a station verification.

python scripts/ch4_region_pair.py OLD_TRIAL NEW_TRIAL FRESH_JSON
The two directories have a 'run' subdirectory. Simulator annotations are optional
post-terminal reporting only. No policy code imports this module.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import sys


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def verify(ok,why):
    if not ok:
        raise ValueError(why)


def run_info(root):
    p=root/'run'
    idea=read(root/'trial.json')
    result=read(p/'executed.json')
    status=read(root/'exit.json')
    pre=rows(p/'prefix.jsonl')
    events=rows(p/'active/events.jsonl')
    obs=[e for e in events if e['event']=='obs']
    actions=[x['action'] for x in pre]
    n=len(actions)
    verify(status['terminal'] and n==result['steps']==status['steps'],'incomplete trial')
    verify(actions==result['actions'] and hashlib.sha256(bytes(actions)).hexdigest()==
           status['executed_sha256']==result['executed_sha256'],'action sequence')
    verify([x['t'] for x in pre]==[x['t'] for x in obs]==list(range(n)),'input sequence')
    verify(actions[-1]==0 or n==500,'early termination')
    cfg=read(p/'single_env.json')
    identity=read(p/'identity.json')
    env=read(p/'birth.json')
    launch=read(p/'launch.json')
    verify(idea['commit']==launch['commit'] and idea['hook']==cfg['hook'] and
           idea['spec_sha256']==cfg['spec_sha256'] and idea['uid']==result['uid'],'hook or receipt')
    verify(env['control']=='live_from_reset','not natural')
    proto={'episode':identity}
    for data,keys in [(cfg,'seed budget spec_sha256 wrapper_sha256 harness voxel_m voxel_memory'),
                      (env,'backend control budget parameters sam2 initial_capacity'),
                      (launch,'source_manifest policy_sha256 runtime step_budget')]:
        for k in keys.split():
            proto[k if k!='budget' or data is not env else 'review_budget']=data[k]
    for key,value in cfg['service_snapshots'].items():
        f=Path(key)/'plan.json'
        verify(hashlib.sha256(f.read_bytes()).hexdigest()==value,'changed service plan')
        doc=read(f)
        if 'ports' in doc:
            proto['vision']={model:[q['module_sha'],q['weight_sha']] for model,q in doc['ports'].items()}
        elif 'model' in doc:
            proto['chat']={s:v for s,v in doc.items() if s!='port'}
    transitions=[]
    trace_keys=('trigger','native_bound','probe_end','station_order','station_failure',
                'surface_certificate','arrival','exposure','review','return_to_native',
                'stop_approved','contradiction','probe_replan','round','axis_trial','native_available')
    post=root/'post/audit.json'
    truth={}
    if post.exists():
        audit=read(post)
        count=audit['summary']
        verify(count['steps']==n==count['depth_match']==count['rgb_match'],'unmatched replay')
        truth={r['t']:r['goals'] for r in audit['records']}
    for i,e in enumerate(events):
        name=e['event']
        if name not in trace_keys and name!='proposal':continue
        row=dict(t=e['t'],event=name,line=i+1,phase=e['phase'])
        if name=='proposal':
            plan=e['plan']
            row.update({k:v for k,v in e['report'].items() if k in (
                'eligible','framed','reason','current_check','preferred_region','regions','selected',
                'current_region','room_candidates','connected_count','side_blocked','support_blocked')})
            row['stations']=plan and {s:plan['goals']['ABC'.index(s)]['xy'] for s in plan['representatives']}
        else:
            row.update({k:v for k,v in e.items() if k in ('verdict','reason','slot','station','queue',
                'rid','passed','goal','actual','xy','votes','remaining','check','attempt','k','adopt')})
        if e['t'] in truth:
            row['visible_pixels_by_id']={str(v['sid']):v['px'] for v in truth[e['t']]}
        transitions.append(row)
    path_m=sum(math.dist(a['gps'],b['gps']) for a,b in zip(pre,pre[1:]))
    metrics=result['metrics']
    summary=dict(uid=result['uid'],steps=n,hook=idea['hook'],commit=idea['commit'],root=str(root),
        first_native_cloud=next((o['t'] for o in obs if o['native_cloud']),None),
        metrics=metrics['metrics'],failure=metrics['failure_reason'],actions=dict(Counter(actions)),
        path_m=path_m,last_action=actions[-1],elapsed_s=sum(p['elapsed_s'] for p in pre),
        events=dict(Counter(e['event'] for e in events)),timeline=transitions,
        sha256_events=hashlib.sha256((p/'active/events.jsonl').read_bytes()).hexdigest())
    return proto,summary,pre


def compare(b,c):
    base,old,x=run_info(b)
    trial,new,y=run_info(c)
    changed=[k for k in sorted(set(base)|set(trial)) if base.get(k)!=trial.get(k)]
    def first(key):
        return next((i for i,(a,z) in enumerate(zip(x,y)) if a[key]!=z[key]),
                    min(len(x),len(y)) if len(x)!=len(y) else None)
    return dict(protocol=base,changed=changed,first_action_difference=first('action'),
                first_input_difference=first('pre'),old=old,new=new)


if __name__=='__main__':
    a,b,c=(Path(f).resolve() for f in sys.argv[1:])
    doc=compare(a,b)
    with c.open('x') as f:json.dump(doc,f,ensure_ascii=False,allow_nan=False,indent=1)
    print({k:doc[k] for k in ('changed','first_action_difference','first_input_difference')})
    for label in ('old','new'):
        r=doc[label]
        print(label,r['steps'],r['metrics']['success'],r['metrics']['spl'],r['path_m'],r['events'])
