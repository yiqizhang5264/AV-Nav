"""Census native object-approach/stair arbitration against complete original action and benchmark geometry."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT=Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research')
INPUTS={'diagnostics/module_events_02/timeline.jsonl.gz':'02ae2945d9319f579d0a0cb4860d1d1fc2d1a4df7483f6962cb0b62c68c74d71',
        'diagnostics/full_opportunities_01/episodes.jsonl':'aeb5e6d1795f0a1ba6add603e1b4a28fc3f53dd8021b2ced0d267cdee27a97ef',
        'data/episode_master_index.csv':'e64d62bb73ea504380fa39559595130850f6de70e2420a2172d191627a88dc19'}
STAIRS={'look_down','look_down_twice','look_up','get_close_to_stair','climb_stair','look_for_downstair','climb_stair_initialize'}
SCHEMA=dict(source='All 2,000 complete historical traces. Include episodes with no legal STOP positions and no eligible actions.',
    entry='Every maximal contiguous span of the seven named staircase modes. look_up_back/look_down_back end that span. Direct competition requires immediate previous native mode navigate. Keep look_for_downstair separate.',
    candidate='Printed near_navigation_counter with no goal_invalidation in the same decision binds a selected goal within 2 m. Explicit object-map nonempty is evidence before arbitration only. No print is unknown. Previous navigate is independent prior-state evidence.',
    distance='Official cached geodesic to the nearest legal viewpoint immediately before the action; strictly <0.1 m. Do not identify the selected object with a legal instance without physical image evidence.',
    controls='All continued navigate-to-navigate decisions form the risk pool. For each direct switch choose a different episode in exact scene/category/deployed policy, minimizing previous selected-goal distance difference, preceding approach length, and initial geodesic difference in that order. Repeat for success-only comparators. Require both values observed when distances are compared. Comparator selection never uses future ranges or query responses.',
    crossings='Keep actual printed stair_routine_success within the interval or exactly at its first exit decision and original traveled_stairs separately. The completion message may accompany pitch restoration. A valid crossing does not establish intrinsic route necessity. Separate counterfactual geometry audit required.',
    outcomes='Entry and during-interval legal opportunity, later native navigation/STOP, natural success, original native target range versus evaluator distance. Descriptive counts and cluster identities; no generic inference of recoverability.')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)


def dump_lines(path,rows):
    with path.open('x') as f:
        for x in rows:f.write(json.dumps(x,allow_nan=False)+'\n')


def value(events,name):
    return next((e['value'] for e in reversed(events) if e['event']==name),None)


def candidate(r):
    tags=[x['event'] for x in r['events']]
    if 'goal_invalidation' in tags:return 'explicit_invalidation'
    if 'near_navigation_counter' in tags:return 'selected_near_goal'
    marks=[tag for tag in tags if tag in ('map_post_true','map_post_false')]
    if marks:return 'last_printed_map_nonempty' if marks[-1]=='map_post_true' else 'last_printed_map_empty'
    if 'existing_cloud_with_detection' in tags:return 'preupdate_cloud_only'
    return 'unknown'


def decision(r,i,meta,start,distances):
    goal_before=value(r[i-1]['events'],'goal_xy_m') if i else None
    labels=[e['event'] for e in r[i]['events']]
    return dict(**meta,t=i,mode=r[i]['mode'],previous=r[i-1]['mode'] if i else None,action=r[i]['action'],
        stdout_line=r[i]['action_line'],preceding_navigate=start,current_evidence=candidate(r[i]),
        event_lines=[e for e in r[i]['events'] if e['event'] in ('existing_cloud_distance_xy_m','near_navigation_counter','goal_invalidation','map_post_true','map_post_false','existing_cloud_with_detection')],
        latest_goal_m=goal_before,previous_goal_m=value(r[i-2]['events'],'goal_xy_m') if i>=2 else None,
        recent_cloud_distance_m=value(r[i]['events'],'existing_cloud_distance_xy_m'),
        recent_counter=value(r[i]['events'],'near_navigation_counter'),goal_invalidated='goal_invalidation' in labels,
        legal_entry=distances[i]<.1,official_distance_entry_m=distances[i])


def compare(entries,pool):
    matched=[]
    for e in entries:
        if e['previous']!='navigate':continue
        choice={}
        for k,success in [('outcome_blind',False),('successful',True)]:
            options=[o for o in pool[e['scene'],e['category'],e['policy']] if o['uid']!=e['uid'] and (not success or o['success']) and (o['latest_goal_m'] is None)==(e['latest_goal_m'] is None)]
            def cost(q):
                distance=abs(q['latest_goal_m']-e['latest_goal_m']) if e['latest_goal_m'] is not None else 0.
                return (distance,abs(q['preceding_navigate']-e['preceding_navigate']),abs(q['initial_m']-e['initial_m']),q['uid'],q['t'])
            if not options:choice[k]=None;continue
            best=min(options,key=cost)
            choice[k]=dict(uid=best['uid'],t=best['t'],success=best['success'],legal=best['legal_entry'],distance_m=best['official_distance_entry_m'],
                           goal_m=best['latest_goal_m'],cost=list(cost(best)),stdout_line=best['stdout_line'])
        matched.append(dict(uid=e['uid'],t=e['t'],controls=choice))
    return matched


def summarize(events):
    return dict(events=len(events),episodes=len({e['uid'] for e in events}),scenes=len({e['scene'] for e in events}),
        success_events=sum(e['success'] for e in events),failure_events=sum(not e['success'] for e in events),
        modes=dict(Counter(e['mode'] for e in events)),candidate=dict(Counter(e['current_evidence'] for e in events)),
        entry_inside=sum(e['legal_entry'] for e in events),any_inside=sum(e['legal_during'] for e in events),
        ever_inside_episodes=len({e['uid'] for e in events if e['ever_legal']}),routine_success=sum(e['routine_success'] for e in events),
        no_resumed_navigation=sum(e['next_navigate'] is None for e in events),durations_median=statistics.median([e['length'] for e in events]) if events else None)


def run(out):
    out.mkdir(exist_ok=False)
    for file,digest in INPUTS.items():
        if sha(ROOT/file)!=digest:raise ValueError('Historical source changed '+file)
    save(out/'registration.json',dict(inputs=INPUTS,source=sha(Path(__file__)),rules=SCHEMA,stair_modes=sorted(STAIRS)))
    values=read_lines(ROOT/'diagnostics/full_opportunities_01/episodes.jsonl');geos={r['episode_uid']:r for r in values}
    with (ROOT/'data/episode_master_index.csv').open(encoding='utf-8-sig') as f:master={r['episode_uid']:r for r in csv.DictReader(f)}
    events=[];eps=[];pool=defaultdict(list);nt=0;used=set()
    with gzip.open(ROOT/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        for l in f:
            x=json.loads(l);uid=x['episode_uid'];r=x['rows'];q=geos[uid];m=master[uid];ds=q['cached_distance_trace_m']
            if uid in used or q['status']!='aligned' or not all(q['checks'].values()) or len(r)+1!=len(ds) or q['actions_sha256']!=hashlib.sha256(bytes(z['action'] for z in r)).hexdigest() or q['episode_row_sha256']!=m['dataset_row_sha256']:
                raise ValueError('Original actions, source mapping or official distances failed')
            used.add(uid);nt+=len(r);streak=0;my=[];exposure=Counter()
            meta=dict(uid=uid,scene=q['scene_id'],category=q['target_category'],policy=m['policy_sha256'],success=int(q['success']),
                      initial_m=q['replay_start_distance_m'],ever_legal=q['opportunities']['ever_inside'],traveled_stairs=q['replay_traveled_stairs'])
            for t,z in enumerate(r):
                if z['policy_step']!=t or (z['distance_m'] is not None and abs(z['distance_m']-ds[t])>.01):raise ValueError('Inconsistent original event time')
                old=r[t-1]['mode'] if t else None;current=z['mode'];entry=current in STAIRS and old not in STAIRS
                if old=='navigate':exposure[current]+=1
                if entry or (old=='navigate' and current=='navigate'):
                    e=decision(r,t,meta,streak,ds)
                    if entry:
                        end=t
                        while end+1<len(r) and r[end+1]['mode'] in STAIRS:end+=1
                        first=next((j for j in range(end+1,len(r)) if r[j]['mode']=='navigate'),None)
                        e.update(end=end,length=end-t+1,legal_during=min(ds[t:end+1])<.1,legal_steps=sum(v<.1 for v in ds[t:end+1]),
                                 best_official_during_m=min(ds[t:end+1]),next_navigate=first,terminal_action=r[-1]['action'],
                                 after=r[end+1]['mode'] if end+1<len(r) else None,
                                 routine_success=any(a['event']=='stair_routine_success' for z2 in r[t:end+2] for a in z2['events']),
                                 later_legal=any(v<.1 for v in ds[end+1:-1]))
                        events.append(e);my.append(e)
                    else:pool[e['scene'],e['category'],e['policy']].append(e)
                streak=streak+1 if current=='navigate' else 0
            eps.append(dict(**meta,native_steps=len(r),prior_navigate_actions=dict(exposure),stair_entries=len(my),direct_entries=sum(e['previous']=='navigate' for e in my)))
    if len(used)!=2000 or nt!=420559:raise ValueError('Coverage mismatch')
    direct=[e for e in events if e['previous']=='navigate'];pairs=compare(events,pool)
    all_ctrl={k:dict(n=sum(bool(m['controls'][k]) for m in pairs),unique_episodes=len({m['controls'][k]['uid'] for m in pairs if m['controls'][k]}),
                     legal_entries=sum(m['controls'][k]['legal'] for m in pairs if m['controls'][k])) for k in ('outcome_blind','successful')}
    outsum=dict(all_sources=len(used),actions=nt,success=sum(e['success'] for e in eps),groups={},controls=all_ctrl,
                prior_navigate_next_actions=dict(sum((Counter(e['prior_navigate_actions']) for e in eps),Counter())))
    for name,group in [('all',events),('direct',direct),('entry_without_preceding_navigate',[e for e in events if e['previous']!='navigate'])]:
        outsum['groups'][name]={'all':summarize(group)}
        for k,mask in [('success',lambda e:e['success']),('failure',lambda e:not e['success']),('ever_legal',lambda e:e['ever_legal']),
                       ('never_legal',lambda e:not e['ever_legal']),('current_selected_near',lambda e:e['current_evidence']=='selected_near_goal')]:
            outsum['groups'][name][k]=summarize([v for v in group if mask(v)])
    dump_lines(out/'events.jsonl',events);dump_lines(out/'population.jsonl',eps);dump_lines(out/'matches.jsonl',pairs)
    save(out/'summary.json',outsum)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);run(p.parse_args().out)