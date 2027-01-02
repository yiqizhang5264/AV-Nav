"""Frozen trajectory replay. Only a first departure per episode is chargeable."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
from ch4_night_floor import ROOT,MAIN,read,digest
from ch4_p0value import entry, POLICIES

UIDS='fa0ad288a0da0cf10d24e387fc6c98fc35a6d62e9aa8a57051fd9d15c0b0a390'
REF='b93e2599c3d2ac87b5be6867b1bdf560c4bb5c7af9963511d1877aaf4ea78c0b'
N=1778


def encoded(x):
    return json.dumps(x,separators=(',',':'),allow_nan=False).encode()


def good(x):
    return x['event']=='exposure' and bool(x['check']['valid'] and x.get('projected'))


def grade(ev, i, decisions, actions):
    d=decisions
    t=d['t']
    end=next((j for j in range(i+1,len(ev)) if ev[j]['event'] in
              ('return_to_native','trigger','stop_approved')),len(ev))
    terminal=ev[end] if end<len(ev) else {}
    until=terminal.get('t',len(actions))
    q=ev[i+1:end]
    is_stop=terminal.get('event')=='stop_approved'
    released=terminal.get('event')=='return_to_native'
    section=[e for e in q if t<=e['t']<until and e['event']=='override']
    continuous=(until>t and [e['t'] for e in section]==list(range(t,until))
                and [e['action'] for e in section]==actions[t:until])
    events=Counter(e['event'] for e in q)
    exposure=[e for e in q if good(e)]
    reviews=[e for e in q if e['event']=='review']
    names={e['name'] for e in exposure}
    used=set()
    pending=[]
    for e in q:
        if e['event']=='review_request':
            pending=e['views']
        elif e['event']=='semantic_request':
            used.update(v['name'] for v in pending if v['name'] in names)
            pending=[]
    side_effects=[]
    if released:
        for e in ev[end+1:]:
            if e['t']!=until or e['event']=='trigger':
                break
            side_effects.append(e)
    evidence=q+side_effects
    native=any(e['event'] in ('native_bound','native_binding','native_joint_certificate',
                       'native_target','switched','switch','handback','native_guard','native_recheck',
                       'handback_filter','navigation_screen','dispute_screen')
               or (e['event']=='obs' and e.get('native_cloud')) for e in evidence)
    writes=sum(e['event']=='update' and bool(e['info'].get('matched') or e['info'].get('updated'))
               for e in q)
    rejection=any(e['event'] in ('object_rejected','negative','navigation_rejection','negative_evidence')
                  or (e['event']=='review' and e.get('verdict')=='negative')
                  or (e['event']=='review_exit_check' and e.get('result')=='observed_no_target')
                  for e in evidence)
    exclusion=rejection or any(e['event'] in ('conflict','evidence_conflict','early_confirmed',
                  'stop_approved','semantic_response','association','switch_proof','confirmation_revoked',
                  'contradiction','contradiction_revoked','navigation_reinstated','dispute_pending',
                  'dispute_resolved','dispute_native','early_review_exit') for e in evidence)
    axis=any(e['event'] in ('axis_observation','first_geometry_acquired','axis_trial',
                             'axis_update','envelope','round','surface_certificate') for e in q)
    boxes=any(e['event'] in ('obs','review_yolo') and e.get('boxes') for e in q)
    # A strict non-yield is a lack of logged instance evidence, not zero information
    # in the world. Require an explicit exit, no target detections, no approval,
    # no reliable rejection, no write, and continuous controller action provenance.
    failed_view=bool((events['station_failure'] or events['exposure']) and not exposure)
    ended=bool(released and continuous)
    plain=bool(ended and failed_view and not (reviews or events['semantic_request'] or exclusion))
    checked={e['t'] for e in q if e['event']=='review_yolo' and e.get('ran') is True and e.get('boxes')==[]}
    all_checked=bool(released and set(range(t+1,until+1))<=checked)
    strict=bool(plain and all_checked and not (boxes or writes or native or axis or events['review_request'])
                and terminal.get('reason') in ('infeasible','station_retry_exhausted','budget',
                                              'route_or_safety','actual_stand','geometry_changed'))
    r=next((e for e in q if e['event'] in ('station_failure','route','exposure','trigger','round',
             'use_actual_stance','native_joint_certificate') or
             (e['event']=='station_recheck' and e.get('passed'))),terminal)
    actual=r.get('t',len(actions))-t
    segment=[e for e in q if e['event']=='override' and t<=e['t']<t+actual]
    complete=bool(r and r['event']!='trigger' and actual>0
                  and [e['t'] for e in segment]==list(range(t,t+actual))
                  and [e['action'] for e in segment]==actions[t:t+actual])
    at=r.get('event')=='exposure'
    return dict(exit=terminal.get('reason') or terminal.get('event','censored'),
                released=ended,continuous=continuous,stop=is_stop,nframes=len(exposure),
                nsent=len(used),review_calls=events['semantic_request'],reviews=len(reviews),
                positive=any(e.get('verdict')=='positive' for e in reviews),
                negative=any(e.get('verdict')=='negative' for e in reviews),
                writes=writes,native=native,axis=axis,any_box=bool(boxes),rejection=rejection,
                no_box_verified=all_checked,evidence_event=exclusion,
                strict=strict,plain=plain,until=until,actions=until-t if continuous else None,
                failed_shots=sum(e['event']=='exposure' and not good(e) for e in q),
                next_good=bool(at and good(r)),next_event=r.get('event','censored'),
                next_t=r.get('t',len(actions)),actual=actual if complete else None)


def process(order,row,ref):
    uid=row['uid']
    path=Path(row['path'])
    assert path.resolve().is_relative_to(ROOT)
    a=read(path/'executed.json')
    ident=read(path/'identity.json')
    launch=read(path/'launch.json')
    env=read(path/'single_env.json')
    actions=a['actions']
    assert a['uid']==uid==str(ident['scene'])+':'+str(ident['row_index'])
    assert ident['episode_sha256']==ref['canonical_sha256']
    assert ident['shard_sha256']==ref['shard_sha256']
    assert len(actions)==a['steps']==row['steps'] and env['budget']==500 and env['seed']==100
    assert 0 not in actions[:-1] and (actions[-1]==0 or len(actions)==500)
    assert a['executed_sha256']==row['action_sha256']==digest(bytes(actions))
    assert int(a['metrics']['success'])==row['success'] and abs(a['metrics']['metrics']['spl']-row['spl'])<1e-6
    assert int(row['source_tag']=='did_not_fail')==int(ref['baseline_success'])
    raw=(path/'active/events.jsonl').read_bytes()
    ev=[json.loads(s)for s in raw.splitlines() if s.strip()]
    assert [e['t']for e in ev if e['event']=='obs']==list(range(len(actions)))
    assert all(e['action']==actions[e['t']]for e in ev if e['event']=='override')
    probe=[];skip=Counter()
    for i,e in enumerate(ev):
        if e['event']!='route' or e['phase']!='trip':
            continue
        d,why=entry(ev[:i+1],i)
        if d is None:
            skip[why]+=1
        else:
            probe.append((i,d))
    # All decisions computed before outcomes. A different policy uses its own first fork.
    cuts={p:next((idx for idx,(_,d) in enumerate(probe) if d['defer'][p]),None)for p in POLICIES}
    scored=[dict(**d,label=grade(ev,i,d,actions)) for i,d in probe]
    return dict(order=order,uid=uid,scene=ident['scene'],category=ident['category'],
                version=launch['commit'],seed=env['seed'],hook=row.get('hook'),path=str(path),
                action_sha=row['action_sha256'],event_sha=digest(raw),episode_sha=ident['episode_sha256'],
                shard_sha=ident['shard_sha256'],spl=row['spl'],base_spl=ref['baseline_spl'],
                success=row['success'],base=ref['baseline_success'],stop=row['stop_source'],
                reason=row['reason'],steps=len(actions),ntrigger=sum(x['event']=='trigger' for x in ev),
                nfail=sum(e['event']=='station_failure' for e in ev),
                nrepair=sum(e['event']=='proposal' and e['repair'] for e in ev),
                nroute=sum(e['event']=='route' and e['phase']=='trip' for e in ev),
                skip=skip,cuts=cuts,items=scored)


def save(path,row):
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    with tmp.open('xb') as f:
        f.write(encoded(row))
    assert not path.exists()
    tmp.replace(path)


def ready():
    return os.getloadavg()[0]<80 and next(int(l.split()[1])for l in Path('/proc/meminfo').read_text().splitlines()
        if l.startswith('MemAvailable:'))>64*2**20


def main(dst,partial=False):
    import fcntl
    assert not os.environ.get('CUDA_VISIBLE_DEVICES','') and os.nice(0)>=15
    assert dst.parent==ROOT and dst.name.startswith('ch4_p0value_')
    seq=read(MAIN/'carryover.json')+[json.loads(s)for s in (MAIN/'results.jsonl').read_bytes().splitlines()
                                      if s.endswith(b'}')]
    seq=seq[:N]
    assert len(set(x['uid'] for x in seq))==N
    assert digest(encoded([(x['uid'],x['action_sha256'],x['path'])for x in seq]))==UIDS
    ref=MAIN/'comparison_reference.json'
    assert digest(ref.read_bytes())==REF
    refs=read(ref)
    version=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    cfg=dict(head=version,source=UIDS,reference=REF,count=N,host=platform.node(),
             python=sys.version,exe=sys.executable,numpy=np.__version__,cmd=sys.argv,
             split='HM3Dv1',policies=list(POLICIES),threads=1,gpu=False,nice=os.nice(0))
    if not partial:
        dst.mkdir()
        save(dst/'settings.json',cfg)
    old=read(dst/'settings.json')
    assert all(cfg[k]==old[k] for k in cfg if k!='cmd') and not (dst/'done.json').exists()
    with (dst/'lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for order,row in enumerate(seq,1):
            target=dst/f'{order:04d}.json'
            if target.is_file():
                prev=read(target)
                assert prev['uid']==row['uid'] and prev['action_sha']==row['action_sha256']
                continue
            if order%40==1 and not ready():
                print('yield_resources',order)
                return
            r=process(order,row,refs[row['uid']])
            save(target,r)
            if order%100==0:print('complete',order,flush=True)
            time.sleep(.029)
        save(dst/'done.json',dict(count=N,end=time.time()))
        print('done',N)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dst',type=Path)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    main(args.dst.resolve(),args.resume)
