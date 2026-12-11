"""Measure intervention compliance and pre-intervention equality from paired native traces."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def yaw_error(x,y):
    return abs((x-y+180.)%360.-180.)


def load(role,folder):
    r=json.loads((folder/'record.json').read_text());trace=lines(folder/'ch4_frontier.jsonl');prefix=lines(folder/'prefix.jsonl');draws=lines(folder/'draws.jsonl')
    if r['arm']!='frontier_'+role or trace[0].get('arm')!=role or not prefix:raise ValueError('Wrong arm or missing prefix')
    obs={x['t']:x for x in prefix};steps={x['t']:x for x in trace if x['event']=='frontier'}
    if len(steps)!=len(trace)-1 or list(obs)!=list(range(len(prefix))):raise ValueError('Repeated or missing action')
    if any(q['executed']!=obs[t]['action'] for t,q in steps.items()):raise ValueError('Action stream mismatch')
    turn=[]
    for t,q in steps.items():
        if q['proposed'] is None:continue
        n=steps.get(t+1);d=obs.get(t+1);yaw=q['scored']['yaw'];expected=q['proposed'];h=q['heading'];event=dict(t=t,native=q['native'],proposed=expected,executed=q['executed'],baseline_would_differ=q['native']!=expected,before_error=yaw_error(yaw,h),next_explore=n is not None,returned_observation=d is not None)
        if n is not None:
            event.update(after_error=yaw_error(yaw,n['heading']),actual_heading_delta=(n['heading']-h+180.)%360.-180.,same_floor=n['floor']==q['floor'],same_neighborhood=n['station'] is not None and math.dist(n['station'],q['station'])<=.35)
        if d is not None:event['next_rgb_changed']=d['pre']['rgb']!=obs[t]['pre']['rgb']
        event['native_refinement_next_observation']=sum(x['t']==t+1 and x.get('caller',{}).get('function')=='detection_refinement' for x in draws)
        turn.append(event)
    tracer=folder/'ch4_frontier.jsonl';return dict(arm=role,success=r['success'],spl=r['spl'],actions=len(prefix),sha256=hashlib.sha256(tracer.read_bytes()).hexdigest(),opportunities=turn,all_frontier_reasons=collections.Counter(q['reason'] for q in steps.values())),obs,draws


def compare(shadow,align):
    s,os,qs=load('shadow',shadow);a,oa,qa=load('align',align);T=min(len(os),len(oa));first=next((t for t in range(T) if os[t]['action']!=oa[t]['action']),None);cut=first if first is not None else T-1
    first_input=next((t for t in range(T) if os[t]['pre']!=oa[t]['pre']),None)
    qkey=lambda rows:[(z['t'],z['request'],z['occurrence'],z['seed'],z['answer_sha256']) for z in rows if z['t']<=cut]
    changes=[q for q in a['opportunities'] if q['executed']!=q['native']];ct=changes[0]['t'] if changes else None
    return dict(shadow=s,align=a,first_actual_action_difference=first,first_observation_difference=first_input,first_intervention=ct,action_difference_equals_intervention=first is not None and first==ct,all_observations_equal_through_divergent_action=first_input is None or first_input>cut,all_request_draws_equal_through_divergent_action=qkey(qs)==qkey(qa),horizon_shorter=T)



def watch(queue):
    import fcntl
    import os
    import time
    spec=json.loads((queue/'schedule.json').read_text())
    with (queue/'compliance.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for j in spec['scheduled_rows']:
            folder=queue/f"fit_{j['offset']:02d}";dest=queue/f"compliance_{j['offset']:02d}.json"
            while not (folder/'completed.json').is_file():
                if list(queue.glob('failure_*.json')):raise RuntimeError('A native wave requires inspection')
                time.sleep(45)
            if dest.is_file():continue
            dirs=[]
            for role in ('shadow','align'):
                cases=[p.parent for p in folder.glob(f'*_frontier_{role}/attempt_*/record.json') if json.loads(p.read_text())['status']=='complete']
                if len(cases)!=1:raise ValueError('Expected a single completed arm');
                dirs.append(cases[0])
            data=compare(*dirs);data.update(uid=j['uid'],schedule_sha256=hashlib.sha256((queue/'schedule.json').read_bytes()).hexdigest())
            tmp=dest.with_name(dest.name+f'.{os.getpid()}_{time.time_ns()}.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));os.link(tmp,dest);tmp.unlink()


if __name__=='__main__':
    import sys
    if sys.argv[1:2]==['watch']:
        ap=argparse.ArgumentParser();ap.add_argument('queue',type=Path);args=ap.parse_args(sys.argv[2:]);watch(args.queue)
    else:
        ap=argparse.ArgumentParser();ap.add_argument('shadow',type=Path);ap.add_argument('align',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args()
        with a.out.open('x') as f:json.dump(compare(a.shadow,a.align),f,indent=2)
