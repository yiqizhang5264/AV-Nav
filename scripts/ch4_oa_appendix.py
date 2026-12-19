"""Inspect only completed, paired trajectories, including an optional round-cap diagnostic."""
import argparse
from pathlib import Path
import json
import math
from ch4_oa_audit import compare, read, lines, digest, require, T0, SID, fork


def inspect(root,name):
    d=root/name
    events=lines(d/'active/events.jsonl')
    trace=lines(d/'prefix.jsonl')
    samples={r['t']:r for r in read(root/('sem_'+name+'.json'))['rows']}
    obs=[r for r in events if r['event']=='obs' and r['t']<=T0]
    out=dict(obs_sha=digest(json.dumps(obs,sort_keys=True).encode()),
             geometry_sha=digest((d/'active/signal/t0190_box00/geometry.json').read_bytes()),
             original_answers=[],tracks=[],events=[],conditional_deferrals=[])
    last=None
    for r in events:
        k,t=r['event'],r['t']
        if k=='review_response':
            answer=json.loads(r['answer']['choices'][0]['message']['content'])
            out['original_answers'].append(dict(t=t,association=answer['association'],verdict=answer['verdict']))
        if k=='trigger':
            step,box=r['lineage'][-1]
            require(step==t,'missing current detection')
            src=samples[t]['raw_boxes'][box]
            g=r['geometry']
            out['tracks'].append(dict(t=t,track=r['track'],rid=r['rid'],sources=r['lineage'],
                previous_delta_m=None if last is None else math.dist(g['center'],last),
                target_hits=src['hits'].get(str(SID),0), dominant=src['top']))
        if k in ('trigger','update'):
            last=r['geometry']['center']
        if k=='deferred' and r['reason']=='episode_round_limit':
            out['conditional_deferrals'].append(t)
        if k in ('trigger','orientation','exposure') and t in samples:
            q=samples[t]
            goal=next((v for v in q['goal_instances'] if v['sid']==SID),{})
            out['events'].append(dict(kind=k,t=t,frame_target_pixels=goal.get('pixels',0),
                distance=q['distance'],action=trace[t]['action']))
    return out


def main(root, output):
    data=compare(root)
    require(data['all_four_paired'],'missing paired replay')
    out={k:inspect(root,k) for k in data['arms']}
    for k in ('obs_sha','geometry_sha'):
        require(len({r[k] for r in out.values()})==1,k)
    cap=root/'cap3'
    if (cap/'sem_G3.json').exists():
        test=compare(cap)['arms']['G3']
        require(not test['issues'],test['issues'])
        path=cap/'G3'
        v=lines(path/'condition.jsonl')
        require(v[-1]==dict(t=T0,released=True) and len(v)==T0+2,'cap condition missing')
        a,b=lines(root/'G3/prefix.jsonl'),lines(path/'prefix.jsonl')
        ev=lines(path/'active/events.jsonl')
        require(sum(e['event']=='proposal' and not e['repair'] for e in ev)<=3,'round cap')
        meta=inspect(cap,'G3')
        meta.update(diff_from_main=fork(b,a), corrections=sum(r['suggestion']!=r['actual'] for r in v[1:-1]),
                    metrics={k:test[k] for k in ('steps','success','seconds','spl','distance_m','replay',
                        'counts','last_mode','override_steps','last_displacement_unobserved','environment',
                        'failures_or_handoffs','matched_t190','action_sha256','orientations')},
                    last_action=b[-1]['action'],xy=next(x['xy'] for x in ev if x['event']=='obs' and x['t']==len(b)-1))
        meta['release_to_terminal_m']=test['replay']['path_m']-sum(
            math.dist(u['gps'],v['gps']) for u,v in zip(b[:T0],b[1:T0+1]))
        meta['path_xy']=[[x['t'],*x['xy']]for x in ev if x['event']=='obs' and x['t']>=T0]
        t=meta['diff_from_main']['first_action_t']
        meta['at_divergence']={}
        for label,base in [('standard',root),('strict',cap)]:
            res=base/'G3'
            details=[r for r in lines(res/'active/events.jsonl') if r['t']==t]
            selected=next(r for r in details if r['event']=='signal')
            sample=next(r for r in read(base/'sem_G3.json')['rows'] if r['t']==t)
            geometry=[]
            for folder in sorted((res/'active/signal').glob(f't{t:04d}_box*')):
                prior=read(folder/'prior.json')['raw']['choices'][0]['message']['content']
                bounds=read(folder/'measurement.json')['robust_bounds_along_tangent_front_up']
                geometry.append(dict(box=folder.name, answer=json.loads(prior),
                                     measured=[hi-lo for hi,lo in zip(bounds[1],bounds[0])]))
            meta['at_divergence'][label]=dict(events=details,observed=sample,geometry=geometry,
                action=lines(res/'prefix.jsonl')[t]['action'])
        out['cap3']=meta
    with output.open('x') as fp:
        json.dump(out,fp,indent=1,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    main(a.root.resolve(),a.output)
