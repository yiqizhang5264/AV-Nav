"""Read-only terminal checks for one completed, unforced live evaluation."""
import hashlib
import json
import math
from pathlib import Path

ORIGINAL = 'ch4_evidence:install'
LATEST = 'ch4_reconcile:latest'
LATEST_SHA = '268995602a817a48f5d617ccf3b6abcc989d9baf51f4c9b68fa206b564c3fc4e'
PITCH = 'ch4_key_view:install'
PITCH_SHA = '4833174403cc49cce7c81ed3fe2fd1429a63c0b28034118e30ceea7d1c242b10'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def collect(run: Path, row: dict, commit: str, chat: Path, first_call: int, *, expected_hook=ORIGINAL) -> dict:
    """Run between episodes on a dedicated lane, before its next model request."""
    try:
        return _collect(run, row, commit, chat, first_call, expected_hook)
    except (OSError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'incomplete terminal artifacts: {exc}') from exc


def _collect(run, row, commit, chat, first_call, expected_hook):
    def read(name):
        return json.loads((run / (name+'.json')).read_bytes())
    def lines(name):
        return list(map(json.loads, (run / (name+'.jsonl')).read_bytes().splitlines()))
    ident, cfg, launch, out = map(read, ['identity','single_env','launch','executed'])
    uid = row['episode_uid']
    check(read('exit')['returncode']==0 and not (run/'failed_requests.jsonl').exists(), 'worker or model failure')
    check(launch['commit']==commit and launch['policy_sha256']==row['active_policy_sha256']
          and cfg['hook']==expected_hook and expected_hook in (ORIGINAL,LATEST,PITCH) and cfg['budget']==500 and cfg['seed']==100
          and read('birth')['control']=='live_from_reset' and cfg['voxel_m']==.15, 'wrong live policy')
    if expected_hook==LATEST:
        check(cfg['hook_sha256']==LATEST_SHA,'wrong reconciliation implementation')
    if expected_hook==PITCH:
        check(cfg['hook_sha256']==PITCH_SHA,'wrong pitch implementation')
    check(uid==out['uid']==f"{ident['scene']}:{ident['row_index']}" and ident['split']=='val'
          and ident['category']==row['target_category'] and cfg['spec_sha256']==row['spec_sha256']
          and ident['episode_sha256']==cfg['sha256_episode']==row['canonical_sha256']
          and ident['shard_sha256']==row['shard_sha256'], 'episode identity mismatch')
    trace, events = lines('prefix'), lines('active/events')
    def get(key):
        return [e for e in events if e['event']==key]
    actions = [r['action'] for r in trace]
    n = len(actions)
    check(0<n<=500 and [r['t'] for r in trace]==[e['t'] for e in get('obs')]==list(range(n))
          and n==out['steps'] and actions==out['actions'] and all(a in range(6) for a in actions)
          and hashlib.sha256(bytes(actions)).hexdigest()==out['executed_sha256']
          and (actions[-1]==0 or n==500) and 0 not in actions[:-1], 'incomplete or inconsistent trajectory')
    check(all(0<=e['t']<n and actions[e['t']]==e['action'] for e in get('override')), 'override mismatch')
    end = out['metrics']
    m = end['metrics']
    check(m['success'] in (0,1) and m['success']==end['success'] and 0<=m['spl']<=1, 'invalid metrics')
    check(first_call>=1, 'invalid first call')
    calls = {int(p.stem[5:]):json.loads(p.read_bytes()) for p in chat.glob('call_*.json')
             if p.stem[5:].isdigit() and int(p.stem[5:])>=first_call}
    at = lambda key: {e['t']:e for e in get(key)}
    counters={}
    if expected_hook in (LATEST,PITCH):
        assertions=at('contradiction')
        changes=at('switched')
        filters=at('handback_filter')
        check(all(f['geometry']=='latest' for f in filters.values()), 'wrong handback geometry')
        check(set(changes)=={t for t,f in filters.items() if f['kept']>0},'missing handback record')
        for t,v in changes.items():
            prev=v['t_evidence']
            check(0<=prev<=t<n and prev in assertions and (run/'active'/f'switch_{t}.npz').is_file(),
                  'missing spatial evidence')
        counters=dict(hook=expected_hook,native_bindings=len(get('native_bound')),
                      contradictions=len(assertions),revoked=len(get('contradiction_revoked')),
                      handback_checks=len(filters),switches=len(changes),switch_steps=sorted(changes))
    req, geom, answers, reviews = map(at, ['review_request','association','semantic_response','review'])
    confirmed = {}
    used = set()
    for q in get('semantic_request'):
        t = q['t']
        r = req[t]
        photos = r['views']
        check(geom[t]['evidence']['status']=='linked' and photos and all(
            p['track_id']==r['track'] and p['uid']==uid and p['round_id']==r['plan']['round_id']
            and p['designated'] and p['valid'] and p['revalidated'] for p in photos), 'unbound review')
        hashes = [hashlib.sha256((run/'active'/(p['name']+'.png')).read_bytes()).hexdigest() for p in photos]
        i = next((i for i,c in calls.items() if i not in used and c['request_sha']==q['request_sha']
                  and c['images']==hashes and c['reply']==answers[t]['answer']), None)
        check(i is not None, 'no matching model receipt')
        used.add(i)
        if reviews.get(t,{}).get('verdict')!='positive':
            continue
        a = reviews[t]['result']
        check(a['conflict']=='no' and a['verdict']=='positive' and
              (len(photos)>1 or (a['basis']=='target_parts' and geom[t]['evidence']['mode']=='single_history')),
              'inconsistent confirmation')
        confirmed[t] = r
    early = get('early_confirmed')
    for e in early:
        r = confirmed[e['t']]
        check(e['remaining'] and e['completed']+e['remaining']==r['prefix_order']
              and e['completed']==[v['station'] for v in r['views']] and r['track']==e['track']
              and all(v['plan_key']==e['plan_key'] for v in r['views']), 'unconfirmed early approach')
    check({e['t'] for e in early}=={t for t,r in confirmed.items() if r.get('prefix_order')}, 'early binding')
    approval = get('stop_approved')
    check(len(approval)==sum(e['action']==0 for e in get('override')), 'unauthorized STOP')
    source = 'native' if actions[-1]==0 else 'budget'
    if approval:
        stop, stand, r = approval[-1], get('stand_check')[-1], confirmed[max(confirmed)]
        check(stop['t']==stand['t']==n-1 and stop['track']==r['track']
              and all(v['plan_key']==stop['plan_key'] for v in r['views'])
              and stand['legacy']['valid'] and stand['shared']['valid']
              and get('override')[-1]['phase']=='dock', 'unverified active STOP')
        source = ('early_' if r.get('prefix_order') else '') + (
            'verified_single_dock' if len(r['views'])==1 else 'verified_dock')
    return dict(uid=uid, success=int(m['success']), spl=float(m['spl']), steps=n, reason=end['failure_reason'],
                stop_source=source, triggers=len(get('trigger')), early_confirmed=len(early),
                early_deferred=len(get('early_deferred')), reviews=len(used), positives=len(confirmed),
                qwen_calls=len(calls), qwen_seconds=sum(c.get('seconds',0.) for c in calls.values()),
                distance_to_goal=m['distance_to_goal'] if math.isfinite(m['distance_to_goal']) else None,
                agrees_with_native_print=out['agrees_with_native_print'], seconds=out['seconds'],
                prior_failures=sum(e['info'].get('status')=='prior_failed' for e in get('signal')),
                action_sha256=out['executed_sha256'],**counters)
