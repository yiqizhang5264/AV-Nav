"""Paired accounting for archived episodes (H), active-only docking (C) and unified docking (D)."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import ch4_joint28_audit as audit


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def outcome(row, path, label, hook, commit=None):
    path = Path(path)
    uid = row['episode_uid']
    raw, ident, env, launch, birth = [audit.read(path/(k+'.json')) for k in
                                      ('executed','identity','single_env','launch','birth')]
    trace = audit.lines(path/'prefix.jsonl')
    acts = [s['action'] for s in trace]
    met = raw['metrics']['metrics']
    digest = hashlib.sha256(bytes(acts)).hexdigest()
    require(uid == raw['uid'] == f"{ident['scene']}:{ident['row_index']}"
            and ident['episode_sha256'] == row['canonical_sha256'] == env['sha256_episode']
            and ident['shard_sha256'] == row['shard_sha256'] and env['seed'] == 100
            and env['budget'] == 500 and env['hook'] == hook
            and birth['control'] == 'live_from_reset' and acts == raw['actions']
            and len(acts) == raw['steps'] and 0 < len(acts) <= 500
            and 0 not in acts[:-1] and (len(acts) == 500 or acts[-1] == 0)
            and all(s['t']==i for i,s in enumerate(trace))
            and raw['executed_sha256'] == digest and met['success'] in (0,1)
            and 0 <= met['spl'] <= 1, 'invalid reset or terminal '+uid)
    if label == 'H':
        require(row['old_actions'] == digest and met['success']==row['main_success']
                and row['old_steps']==len(acts) and row['old_spl']==met['spl']
                and bool(met['success'])==(row['tier']=='success'), 'history drift '+uid)
        owner, calls = row['old_stop'], None
    else:
        require(audit.read(path.parent/'exit.json')['code']==0, 'bad supervisor exit')
        receipt = path.parent/'verified.json'
        audit.verify(receipt, row, hook, commit)
        rec = audit.read(receipt)
        owner, calls = rec['stop_source'], rec['qwen_calls']
        require(launch['policy_sha256'] == row['active_policy_sha256'], 'native source mismatch')
    ev = audit.lines(path/'active/events.jsonl')
    entries = [e for e in ev if e['event']=='native_joint_certificate']
    active = {}
    for e in ev:
        if e['event']=='native_joint_live':
            active[e['t']] = e['key']
    overrides = [e['t'] for e in ev if e['event']=='override' and e['phase']=='dock'
                 and e['t'] in active]
    if label == 'D':
        from ch4_native_audit import native_stop
        get = lambda tag:[e for e in ev if e['event']==tag]
        approvals = get('stop_approved')
        native = [e for e in approvals if str(e['plan_key']).startswith('native/')]
        require(bool(native)==(owner=='verified_native_joint_dock'), 'unbound stop owner')
        if native:
            require(native_stop(native,get,len(acts),require)==owner,'bad terminal')
    return dict(uid=uid, group=row['tier'], path=str(path), matched=row['matched'],
                action_sha256=digest, commit=launch['commit'], hook=hook,
                pose=[ident[k] for k in ('start_position','start_rotation','goal_views_sha')],
                success=int(met['success']),spl=met['spl'],steps=len(acts),source=owner,
                stop_t=len(acts)-1 if acts[-1]==0 else None, qwen_calls=calls,
                travel_m=sum(math.dist(v['gps'],w['gps']) for v,w in zip(trace,trace[1:])),
                entries=[e['t'] for e in entries], overrides=overrides,
                deferred=dict(Counter(e['reason'] for e in ev if e['event']=='native_joint_deferred')),
                native_dock_stop=owner=='verified_native_joint_dock')


def paired(old,new,reference):
    require(old['uid']==new['uid'] and old['pose']==new['pose'], 'different episode or start')
    roots = [Path(q['path']) for q in (old,new)]
    a,b = (audit.lines(p/'prefix.jsonl') for p in roots)
    def fork(k):
        return next((x['t'] for x,y in zip(a,b) if x[k]!=y[k]),None)
    act,pre = fork('action'),fork('pre')
    first = next(iter(new['entries']),None)
    aligned = causal_candidate = False
    if first is not None and first < min(len(a),len(b)) and reference=='C':
        evs = [audit.lines(p/'active/events.jsonl') for p in roots]
        def signature(rows):
            return [(e['t'],e['event'],e.get('votes'),e.get('queries'),e.get('live_ids'),
                     e.get('boxes'), e.get('verdict'),e.get('request_sha'))
                    for e in rows if e['t']<=first and e['event'] in
                    ('obs','native_bound','native_binding','review','semantic_request')]
        cert = next(e for e in evs[1] if e['event']=='native_joint_certificate')
        def voted(rows):
            return (any(e['t']==first and e['event']=='native_bound'
                        and e['votes'].get(str(cert['idx']))=='yes' for e in rows)
                    and any(e['t']==first and e['event']=='native_binding' and any(
                        q['result']=='committed' and q.get('mask_digest')==cert['digest']
                        for q in e['queries']) for e in rows))
        aligned = (all(voted(e) for e in evs) and signature(evs[0])==signature(evs[1])
                   and (pre is None or pre>first) and (act is None or act>=first))
        causal_candidate = aligned and act in new['overrides'] and (pre is None or pre>act)
    return dict(uid=new['uid'],group=new['group'],reference=reference,old=old['success'],
                new=new['success'],saved=old['steps']-new['steps'],steps_old=old['steps'],
                steps_new=new['steps'],spl_old=old['spl'],spl_new=new['spl'],
                spl_pp=100*(new['spl']-old['spl']),saved_m=old['travel_m']-new['travel_m'],
                first_action=act, first_pre=pre,first_entry=first,
                controlled=bool(new['overrides']),joint_stop=new['native_dock_stop'],
                native_joint_entries=new['entries'],controlled_steps=len(new['overrides']),
                stop_t=new['stop_t'],stop_source=new['source'],deferred=new['deferred'],
                aligned_entry=aligned if reference=='C' else None,
                aligned_dock_fork=causal_candidate if reference=='C' else None,
                path_old=old['path'],path_new=new['path'])


def summarize(pairs):
    def calc(rows):
        n=len(rows)
        diff=lambda a,b: [x['uid'] for x in rows if x['old']==a and x['new']==b]
        def avg(key):
            return sum(v[key] for v in rows)/n if n else None
        plus,minus=diff(0,1),diff(1,0)
        return dict(n=n,success_before=sum(v['old'] for v in rows),
                    success_after=sum(v['new'] for v in rows),gains=plus,losses=minus,
                    net=len(plus)-len(minus),mean_saved=avg('saved'),mean_saved_m=avg('saved_m'),
                    mean_spl_old=avg('spl_old'),mean_spl_new=avg('spl_new'),spl_pp=avg('spl_pp'),
                    entered=sum(v['first_entry'] is not None for v in rows),
                    controlled=sum(v['controlled'] for v in rows),
                    native_joint_stops=sum(v['joint_stop'] for v in rows),
                    failed_joint_stops=[v['uid'] for v in rows if v['joint_stop'] and not v['new']],
                    aligned_fork_gains=[v['uid'] for v in rows if v['aligned_dock_fork'] and v['uid'] in plus],
                    aligned_fork_losses=[v['uid'] for v in rows if v['aligned_dock_fork'] and v['uid'] in minus])
    return dict(all=calc(pairs),miss=calc([v for v in pairs if v['group']=='miss']),
                success=calc([v for v in pairs if v['group']=='success']),
                both_success=calc([v for v in pairs if v['old'] and v['new']]))
