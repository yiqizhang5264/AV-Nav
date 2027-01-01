"""Read completed P0 trajectories only. The policy never imports this file."""
import hashlib
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def scan(events):
    checks, exits = [], []
    for x in events:
        if x['event']=='stand_check':
            a,b=x['legacy'],x['shared']
            d=[a['distance'], b['distance']]
            ok=[.35<=z<=.85 for z in d]
            checks.append(dict(t=x['t'],distance=d,in_range=ok,valid=[a['valid'],b['valid']],
                          fraction=[a['fraction'],b['fraction']],free=[a['free'],b['free']],
                          pure_distance=all(y['free'] and abs(y['yaw_error_deg'])<=15.001
                              and y['approved_offset']<=.036 and y['points']>0
                              and y['pixels_supported']>=min(20,y['points'])
                              and y['fraction']>=.10 for y in (a,b))))
        elif x['phase']=='dock' and x['event']=='return_to_native':
            check=checks[-1] if checks and checks[-1]['t']==x['t'] else None
            why=x['reason']
            if (why=='insufficient_stop_support' and check and check['pure_distance']
                    and check['valid'][0] and not check['in_range'][1]):
                why='shared_distance_veto'
            exits.append(dict(t=x['t'],reason=why,raw=x['reason']))
    active=[x['t'] for x in checks if not all(x['in_range'])]
    return dict(entered=bool(checks or exits or any(x['phase']=='dock' for x in events)),
                distance_steps=active,checks=checks,exits=exits,
                approved=[x['t'] for x in events if x['event']=='stop_approved'])


def eligible(rec):
    # All previously successful B episodes are controls, including zero exposure.
    return rec['entered'] or bool(rec['success'])


def priority(r):
    if not r['success']:
        cls=0 if any(x['reason']=='shared_distance_veto' for x in r['exits']) else 1
    else:
        cls=2 if r['distance_steps'] else 3 if r['entered'] else 4
    return cls,r['steps'],r['uid']


def verify(receipt, row, hook, commit):
    rec=read(receipt)
    path=receipt.parent/'run'
    if Path(rec['path'])!=path:
        raise ValueError('wrong receipt directory')
    data,ident,env,birth,launch=[read(path/(k+'.json')) for k in
                                 ('executed','identity','single_env','birth','launch')]
    steps=lines(path/'prefix.jsonl')
    acts=[p['action'] for p in steps]
    if not (rec['uid']==data['uid']==row['episode_uid']==f"{ident['scene']}:{ident['row_index']}"
            and ident['episode_sha256']==row['canonical_sha256']==env['sha256_episode']
            and ident['shard_sha256']==row['shard_sha256'] and env['spec_sha256']==row['spec_sha256']
            and launch['commit']==commit and env['hook']==rec['hook']==hook
            and env['seed']==100 and env['voxel_m']==.15 and env['budget']==500
            and birth['control']=='live_from_reset' and rec['steps']==len(acts)==data['steps']
            and hashlib.sha256(bytes(acts)).hexdigest()==rec['action_sha256']==data['executed_sha256']
            and data['actions']==acts and 0 not in acts[:-1] and (acts[-1]==0 or len(acts)==500)
            and rec['success']==data['metrics']['metrics']['success']
            and rec['spl']==data['metrics']['metrics']['spl']):
        raise ValueError('identity, metrics or live terminal verification failed for '+row['episode_uid'])
    ev=lines(path/'active/events.jsonl')
    info=scan(ev)
    if info['approved'] and not (info['approved']==[len(acts)-1] and acts[-1]==0
            and info['checks'][-1]['t']==len(acts)-1 and all(info['checks'][-1]['valid'])):
        raise ValueError('missing measured joint evidence')
    return dict(info,**{k:rec[k] for k in ('uid','success','reason','spl','steps','stop_source',
                                          'hook','path','exit_t','reviews','action_sha256')},
                joint=[dict(t=e['t'],reason=e['reason'],action=e.get('action'))
                       for e in ev if e['event']=='joint_reposition'])


def compare(b,c,prior=False):
    dirs=[Path(x['path']) for x in (b,c)]
    if b['uid']!=c['uid'] or read(dirs[0]/'identity.json')!=read(dirs[1]/'identity.json'):
        raise ValueError('not matched')
    p,q=(lines(d/'prefix.jsonl') for d in dirs)
    def first(field):
        return next((x['t'] for x,y in zip(p,q) if x[field]!=y[field]),None)
    fork=first('action')
    pre=first('pre')
    events=[lines(d/'active/events.jsonl') for d in dirs]
    # The first change of controller state can precede the first change of
    # discrete action. Do not treat extra checks *caused* by continued docking
    # on later steps as evidence of a pre-existing difference.
    entry=next((x['t'] for x in c['joint']),None)
    cut=entry if entry is not None else fork
    def signature(ev):
        return [(e['t'],e['event'],e.get('request_sha'),e.get('result'),e.get('evidence'),
                 e.get('track'),e.get('legacy'),e.get('shared'),e.get('boxes'))
                for e in ev if e['event'] in ('semantic_request','review','association','early_review_exit',
                                               'stand_check','obs') and (cut is None or e['t']<=cut)]
    equal=signature(events[0])==signature(events[1])
    gate_match=(entry is not None and (pre is None or pre>entry)
                and (fork is None or fork>=entry) and equal
                and all(any(e['t']==entry and e['event']=='stand_check' for e in ev) for ev in events))
    match=(gate_match and fork is not None and (pre is None or pre>fork) and equal
           and any(e['t']==fork and e['phase']=='dock' and e['event'] in ('control','override','return_to_native','stand_check') for e in events[1])
           and any(e['t']<=fork for e in c['joint']))
    return dict(uid=b['uid'], prior=prior, B=b['success'],C=c['success'],steps_B=b['steps'],steps_C=c['steps'],
                spl_B=b['spl'],spl_C=c['spl'],saved=b['steps']-c['steps'],spl_pp=100*(c['spl']-b['spl']),
                first_action=fork,first_pre=pre,first_joint=entry,same_on_entry=gate_match,equal_evidence=equal,aligned_dock_fork=match,
                same_actions=b['action_sha256']==c['action_sha256'],entered_B=b['entered'],
                distance_B=bool(b['distance_steps']),joint_C=bool(c['joint']),
                B_exits=b['exits'],C_exits=c['exits'],C_approved=c['approved'],
                B_path=b['path'],C_path=c['path'])


def stats(rows):
    n=len(rows)
    return dict(n=n,fail_B=sum(not x['B']for x in rows),success_B=sum(x['B']for x in rows),
                rescued=sum(x['C']>x['B'] for x in rows),lost=sum(x['C']<x['B'] for x in rows),
                retained=sum(x['C'] and x['B'] for x in rows),
                aligned_rescued=sum(x['C']>x['B'] and x['aligned_dock_fork']for x in rows),
                aligned_lost=sum(x['C']<x['B'] and x['aligned_dock_fork']for x in rows),
                activated=sum(x['joint_C']for x in rows),
                saved=sum(x['saved']for x in rows)/n if n else None,
                spl_pp=sum(x['spl_pp']for x in rows)/n if n else None)
