"""Post-hoc checks for a complete from-reset policy execution. Never imported by navigation."""
import argparse
import json
import math
from pathlib import Path
from PIL import Image
from ch4_assoc_env import load, save, sha, digest, check
from ch4_assoc_terminal import audit_surfaces


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def audit_prefix(req,events):
    """Bind an early decision to this round's actual ordered, completed stations."""
    order=req['prefix_order']
    views=req['views']
    plan=req['plan']
    taken=[s['station'] for s in views]
    k=len(taken)
    t=req['t']
    orders=[e for e in events if e['event']=='station_order' and plan['t0']<=e['t']<=t]
    check(req['phase']=='trip' and 0<k<len(order)==len(plan['groups'])
          and sorted(order)==sorted(plan['representatives'])
          and orders and orders[0]['queue']==order and taken==order[:k]
          and views[-1]['t']==t and all(v['plan_key']==orders[-1]['plan_key'] for v in views),
          'not an active prefix')
    for v in views:
        check(any(e['event']=='exposure' and e['t']==v['t'] and e['name']==v['name']
                  and e['slot']==v['station'] and e['check']['valid'] for e in events),
              'prefix exposure')
    approved=[e for e in events if e['event']=='early_confirmed' and e['t']==t]
    reviews=[e for e in events if e['event']=='review' and e['t']==t and e['verdict']=='positive']
    check(len(approved)==len(reviews)<=1,'prefix verdict')
    if approved:
        a=approved[0]
        check(a['track']==req['track']==plan['track_id'] and a['rid']==plan['round_id']
              and a['completed']==taken and a['remaining']==order[k:]
              and a['plan_key']==orders[-1]['plan_key'] and reviews[0]['result']['conflict']=='no'
              and any(e['event']=='stand_check' and e['t']==t for e in events),'unbound early approach')


def compare(run, reference):
    check(load(run/'identity.json') == load(reference/'identity.json'), 'incompatible datasets')
    a, b = rows(run/'prefix.jsonl'), rows(reference/'prefix.jsonl')
    first = {}
    for key in ('pre','action','gps'):
        first[key] = next((i for i,(x,y) in enumerate(zip(a,b)) if x[key] != y[key]), None)
    return dict(compared=min(len(a),len(b)), first_diff=first, source=str(reference))


def check_run(p):
    r, dst = p.run, p.out
    active = r/'active'
    logs = rows(r/'prefix.jsonl')
    events = rows(active/'events.jsonl')
    def get(k):
        return [e for e in events if e['event']==k]
    result = load(r/'executed.json')
    actions = [v['action'] for v in logs]
    n = len(logs)
    last = n-1
    check(load(r/'exit.json')['returncode']==0 and result['agrees_with_native_print'], 'worker')
    hook=load(r/'single_env.json')['hook']
    check(hook in ('ch4_birth:install','ch4_evidence:install'), 'wrong hook')
    if hook=='ch4_evidence:install':
        check(load(r/'birth.json')['control']=='live_from_reset','guarded run')
        check(all(1<=v['rid']<=3 for v in get('round')), 'round cap')
        for k in {v['track'] for v in get('round')}:
            ids=[v['rid'] for v in get('round') if v['track']==k]
            check(ids==list(range(1,len(ids)+1)), 'budget reuse')
        for v in get('budget_check'):
            if v['reason']:
                check(all(x['t']!=v['t'] for x in get('trigger')),'ignored budget refusal')
    check([v['t'] for v in logs] == [v['t'] for v in get('obs')] ==
          [v['t'] for v in get('allocation')] == list(range(n)), 'not contiguous')
    check(actions==result['actions'] and sha(bytes(actions))==result['executed_sha256'], 'action trace')
    check(0<n<=500 and (actions[-1]==0 or n==500) and 0 not in actions[:-1], 'terminal')
    check(all(a['action']==actions[a['t']] for a in get('override')), 'control mismatch')
    check(not (r/'failed_requests.jsonl').exists(), 'failed native requests')
    failures = [v['t'] for v in get('signal') if v['info']['status']=='prior_failed']
    m = result['metrics']['metrics']
    golden = load(p.replay/'golden.json')
    check(golden['actions']==actions and golden['over'] and all(
          abs(v-m[k])<1e-5 for k,v in golden['metrics'].items()), 'replay')
    sem = load(p.sem)
    check(sem['uid']==result['uid'] and sem['steps']==n and abs(sem['path_m']-golden['path_m'])<.001 and
          sem['n_rgb_exact']==sem['n_checked'] and abs(sem['terminal']-m['distance_to_goal'])<.0001, 'semantic replay')
    check(bool(m['success']) == (actions[-1]==0 and m['distance_to_goal']<.1),'evaluation')
    checks = []
    for req in get('review_request'):
        v = req['views']
        early=req.get('prefix_order') is not None
        check(len(set(it['t'] for it in v))==len(v), 'duplicate exposure')
        if early:
            audit_prefix(req,events)
        else:
            check(len(v)==len(req['plan']['groups']), 'view count')
        hashes = []
        for it in v:
            path = active/(it['name']+'.png')
            with Image.open(path) as photo:
                check(sha(photo.tobytes())==it['rgb_sha256'], 'recorded RGB')
            check(it['round_id']==req['plan']['round_id'] and it['track_id']==req['track'] and
                  it['valid'] and it['revalidated'] and it['designated'], 'invalid station')
            hashes.append(digest(path))
        associations = [a['evidence'] for a in get('association') if a['t']==req['t']]
        check(len(associations)==1, 'missing geometry')
        query = [a for a in get('semantic_request') if a['t']==req['t']]
        if query:
            check(associations[0]['status']=='linked', 'unlinked photos')
            if hook=='ch4_evidence:install':
                cert=[x for x in get('surface_certificate') if x['t']==req['t']]
                check(len(cert)==1 and cert[0]['reason'] is None and
                      cert[0]['order']==[x['station'] for x in v] and
                      all(z['outside']==0 for z in cert[0]['details'].values()),'unverified surface')
            calls = [load(f) for src in [p.service]+p.extra_service for f in src.glob('call_*.json')]
            matches = [c for c in calls if c['request_sha']==query[0]['request_sha']]
            check(len(matches)==1 and matches[0]['images']==hashes, 'wrong model inputs')
            if len(v)==1:
                g=associations[0]
                triggers=[e for e in get('trigger') if e['track']==req['track'] and e['t']<=req['t']]
                check(g.get('mode')=='single_history' and matches[0]['kind']=='active_single'
                      and (early or (req['plan']['groups']==['ABC'] and
                                     req['plan']['representatives']==[v[0]['station']]))
                      and g['source_t']<v[0]['t']==req['t'] and triggers
                      and triggers[-1]['t']==g['source_t']
                      and [g['source_t'],g['source_index']] in triggers[-1]['lineage']
                      and (g['distance_m']>=.25-1e-5 or g['angle_deg']>=30.-1e-3)
                      and g['image_support']['passed']
                      and all(g['image_support'][k]['in_both']>0 for k in ('H__A','A__H'))
                      and all(g['details'][k]['status']=='pass' for k in ('H__A','A__H')),
                      'single review origin or association')
            check(matches[0]['reply']==next(x['answer'] for x in get('semantic_response') if x['t']==req['t']), 'reply')
        checks.append(dict(t=req['t'], early=early, planned=len(req['plan']['groups']),
                  stations=[(i['station'],i['t']) for i in v],
                  geometry=associations[0]['status'], sent=bool(query),
                  review=[i['verdict'] for i in get('review') if i['t']==req['t']]))
    approved = get('stop_approved')
    source = 'native' if actions[-1]==0 else 'budget'
    if approved:
        check(actions[-1]==0 and len(approved)==1 and approved[0]['t']==last and
              get('override')[-1]['action']==0 and get('override')[-1]['phase']=='dock', 'stop source')
        check(get('review')[-1]['verdict']=='positive' and get('review')[-1]['result']['conflict']=='no' and
              get('review_request')[-1]['track']==approved[0]['track'] and
              all(x['plan_key']==approved[0]['plan_key'] for x in get('review_request')[-1]['views']), 'unbound stop')
        state = get('stand_check')[-1]
        check(state['t']==last and all(state[k]['valid'] for k in ('legacy','shared')), 'unsafe stop')
        check(last-get('trigger')[-1]['t'] < 96, 'over local budget')
        if len(get('review_request')[-1]['views'])==1:
            check(get('review')[-1]['result']['basis']=='target_parts','single stop without parts')
            source='verified_single_dock'
        else:
            source = 'verified_dock'
        if get('review_request')[-1].get('prefix_order') is not None:
            source='early_'+source
    else:
        check(not any(a['action']==0 for a in get('override')), 'unapproved stop')
    dst.mkdir(exist_ok=False)
    active_t = {i['t'] for i in get('override')}
    motion = rows(p.replay/'motion.jsonl')
    check([x['t'] for x in motion]==list(range(n)) and
          [x['action'] for x in motion]==actions, 'wrong movement trace')
    check(abs(sum(x['step_m'] for x in motion)-golden['path_m'])<1e-6,'motion length')
    # Count actual review overrides per plan. Never charge native moves after a return.
    slots = []
    live = None
    for event in events:
        t=event['t']
        if event['event']=='round':
            live=dict(track=event['track'],rid=event['rid'],begin=t,actions=[],path_m=0.,hits=[])
            slots.append(live)
        if event['event']=='override' and live is not None:
            live['actions'].append(t)
            live['path_m']+=motion[t]['step_m']
            if motion[t]['hit']:live['hits'].append(t)
        if event['event']=='return_to_native':
            live=None
    standalone=sorted(active_t-set(t for s in slots for t in s['actions']))
    save(dst/'control_cost.json',dict(per_round=slots,other_overrides=standalone,
         outside_m=sum(motion[t]['step_m'] for t in standalone),
         note='Other overrides include probe turns and leveling after return. Measured travel, not incremental cost.'))
    run = dict(uid=result['uid'],metrics=m,steps=n,stop_source=source,path_m=golden['path_m'],
        hook=hook,continued_budgets=get('budget_check'),surface_checks=get('surface_certificate'),
        terminal=last,collisions=golden['collisions'],override_steps=len(active_t),
        override_path_m=sum(v['step_m'] for v in motion if v['t'] in active_t),
        override_hits=[t for t in golden['collisions'] if t in active_t],
        action_sha=result['executed_sha256'],seconds=result['seconds'],review=checks,
        semantic_frames=sem['n_rgb_exact'],prior_failed=failures,
        first_native_cloud=next((o['t'] for o in get('obs') if o['native_cloud']),None),
        triggers=[v['t'] for v in get('trigger')],rounds=get('round'),returns=get('return_to_native'),
        early_confirmed=get('early_confirmed'),early_deferred=get('early_deferred'),
        allocation_max=[max(v['maps'][i][0] for v in get('allocation')) for i in (0,1)],
        comparison=compare(r,p.reference),commit=load(r/'launch.json')['commit'])
    if approved:
        trigger = run['triggers'][-1]
        save(dst/'branches.json',dict(t=trigger,branches={'final':actions[trigger:-1]}))
    save(dst/'audit.json',run)
    print(json.dumps(run,ensure_ascii=False))


def terminal(run, out, poses):
    r = load(out/'audit.json')
    results = load(poses/'results.json')
    spot = results['branches']['final']
    check(spot['exposure_t']==r['terminal'],'exposure')
    with Image.open(run/'active/stop.png') as raw, Image.open(poses/spot['image']) as rep:
        check(raw.tobytes()==rep.tobytes(),'image mismatch')
    last = [v for v in rows(run/'active/events.jsonl') if v['event']=='stand_check'][-1]
    check(math.dist(spot['actual']['xy'],last['xy'])<.001,'terminal position')
    support = audit_surfaces(run/'active',poses,spot,results['instance'],last)
    save(out/'terminal.json',dict(sid=results['instance'],pixels=spot['target_pixels'],
          edges=spot['edge_pixels_LRTB'],support=support,final_stand=last))
    print(support)


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    for name in ('run','reference','service','replay','sem','out'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--poses',type=Path)
    cli.add_argument('--extra-service',type=Path,action='append',default=[])
    p=cli.parse_args()
    if p.poses:
        terminal(p.run,p.out,p.poses)
    else:
        check_run(p)
