"""Register matched natural navigation outcomes blind, then evaluate an independently frozen adapter."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from canonical_baseline_queue import BASE,LIVE,LOCK,RUNNER,SERVICES
from canonical_pair_report import PAIR_FIELDS,paired_aggregate,record
from frozen_candidate import verify
from resume_episode import atomic_json,canonical_hash,file_hash,verify_frozen
from service_generation import resolve_service,immutable_hash


ORIGINAL=BASE/'ch4_native_2000_20261212_a'
QUEUES=BASE/'ch4_20261211_split/cohorts_v1'
PUBLIC_SHA='8557ce4072776adf2b24d703554e368ac576a35ed21cbc4c0b29a015f60e37b4'
HELD_SHA='ecdd20f0e882b1d2178b5ef334dbbe820d259b5f82e10f84aa003db1a38a83f1'
HISTORY_SHA='3834ee81c7e0597bf0ce7d52e8839569a13a190234396619df10305a50dc0be5'
BASE_REGISTRY='ca0da4c8b2f94f15b1e628e9b76854e3a1c6db36c8532af8f3bd07234eb7bd89'


def read(p):return json.loads(p.read_bytes())


def immutable(path, value):
    if path.exists():
        if read(path)!=value:raise ValueError('Registration differs: '+str(path))
    else:atomic_json(path,value)


def enrollment(out):
    raw=QUEUES/'register.json'
    if file_hash(raw)!=PUBLIC_SHA or file_hash(ORIGINAL/'registry.json')!=BASE_REGISTRY:raise ValueError('Public registry changed')
    meta=read(raw)['queues'];held=meta['heldout']
    if (held['episodes'],held['scenes'],held['file_sha256'])!=(192,16,HELD_SHA):raise ValueError('Public independent cohort does not match')
    if meta['historical_discovery']['file_sha256']!=HISTORY_SHA:raise ValueError('Historical cohort changed')
    out.mkdir(parents=True,exist_ok=True)
    tools=['frozen_pair_protocol.py','frozen_candidate.py','recoverable_native.py','canonical_pair_report.py','resume_episode.py','diagnostic_output.py','full_native_2000.py']
    plan=dict(schema='ch4-paired-release-full-native-v2',source_public_digest=PUBLIC_SHA,original_registry=BASE_REGISTRY,
        cohorts={k:{n:meta[k][n] for n in ['episodes','scenes','file_sha256']} for k in ['fit','historical_discovery','heldout']},
        natural_step_budget=500,seed=100,full_pair_only=True,isolated_candidate=True,
        executor={n:file_hash(Path(__file__).with_name(n)) for n in tools},base_worker=str(RUNNER),
        source_policy='Frozen native canonical 52dd9ab, bounded voxel lookup, unchanged native output with every generated JPEG archived and verified.',
        endpoints=['failure_to_success','success_to_failure','net_recovered','SR percentage points','SPL','steps','pre-action GPS path metres','Qwen requests','wall seconds'],
        uncertainty='3,000 physical-scene cluster bootstrap replicates, seed 20261212; keep all selected identities.',
        unlock='No heldout row or result opened at registration. Before materializing any independent row, validate fixed source code, config and additional weights and a genuine 500-step-budget training-source pair with a natural terminal for this very artifact.',
        artifacts='No candidate has been inferred from enrollment. The release file is created only by verified runtime evidence.')
    immutable(out/'protocol.json',plan)
    return plan


def artifact_for(path,digest):
    a=verify(path,digest)
    original=read(ORIGINAL/'registry.json')
    if a['shared_services_sha256']!=immutable_hash(SERVICES) or a['native_environment_sha256']!=original['environment_sha']:
        raise ValueError('Candidate comparable environment differs')
    return a


def release_checked(out,artifact,digest):
    proof=out/'method_release.json'
    if not proof.is_file():raise ValueError('No verified final method release; protected dataset stays closed')
    a=artifact_for(artifact,digest);r=read(proof)
    if r['artifact']!=digest or r['git_commit']!=a['git_commit'] or r['protocol_sha']!=file_hash(out/'protocol.json'):
        raise ValueError('Release/protocol differs from frozen artifact')
    return fit_evidence(out,digest,r['fit_evidence'])


def setup_role(out,role,artifact,digest):
    if role not in ('fit','historical_discovery','heldout'):raise ValueError('Unknown evaluation cohort')
    if role!='fit':release_checked(out,artifact,digest)
    reference=read(ORIGINAL/'registry.json');meta=read(out/'protocol.json')['cohorts'][role]
    if role=='historical_discovery':
        left=ORIGINAL
        queue=reference['queue']
        specs={row['index']:read(ORIGINAL/'specs'/f"{row['index']:04}.json") for row in queue}
    else:
        # This is the only read of the protected queue. Every non-fit caller must have verified release first.
        records_path=QUEUES/(role+'.jsonl')
        if file_hash(records_path)!=meta['file_sha256']:raise ValueError('Registered cohort source differs')
        rows=[json.loads(l) for l in records_path.read_bytes().splitlines()]
        if len(rows)!=meta['episodes'] or len({r['uid'] for r in rows})!=len(rows) or len({r['scene'] for r in rows})!=meta['scenes']:
            raise ValueError('Cohort materialization incomplete')
        if role=='fit':rows=rows[:1]
        left=out/role/'baseline';queue=[];specs={}
        desired={}
        for r in rows:desired.setdefault(r['source'],[]).append(r)
        selected={}
        for source,group in desired.items():
            path=Path(source)
            if file_hash(path)!=group[0]['source_sha256'] or any(v['source_sha256']!=group[0]['source_sha256'] for v in group):
                raise ValueError('Source shard differs')
            with gzip.open(path,'rt') as f:episodes=json.load(f)['episodes']
            selected.update({r['uid']:episodes[r['row_index']] for r in group})
            del episodes
        template=read(ORIGINAL/'specs/0000.json')
        for i,r in enumerate(rows):
            if r['cohort']!=role:raise ValueError('Wrong cohort identity')
            path=Path(r['source']);sl=r['uid'].split('/')
            ep=selected[r['uid']]
            if (hashlib.sha256(json.dumps(ep,sort_keys=True).encode()).hexdigest()!=r['row_sha256'] or
                    sl!=['hm3dv1',sl[1],r['scene'],str(r['row_index'])] or sl[1] not in ('train','val') or
                    str(ep['episode_id'])!=r['raw_episode_id'] or ep['start_position']!=r['start_position'] or
                    ep['start_rotation']!=r['start_rotation'] or ep['object_category']!=r['category']):
                raise ValueError('Source row differs from frozen registry')
            specs[i]=dict(template,scene=r['scene'],row_index=r['row_index'],raw_episode_id=ep['episode_id'],category=r['category'],
                          split=sl[1],source=str(path),row_sha256=r['row_sha256'],shard_sha256=r['source_sha256'],canonical_episode_sha256=canonical_hash(ep))
            queue.append(dict(index=i,uid=r['uid'],scene=r['scene'],spec_sha=canonical_hash(specs[i])))
    right=out/role/'candidate'
    for folder,is_candidate in [(left,False),(right,True)]:
        if folder==ORIGINAL:continue
        (folder/'specs').mkdir(parents=True,exist_ok=True)
        listing=[]
        for row in queue:
            i=row['index'];spec=dict(specs[i])
            if is_candidate:
                spec.update(arm='frozen_candidate',candidate_artifact=str(artifact.resolve()),candidate_artifact_sha256=digest,
                            native_environment_sha256=reference['environment_sha'])
            immutable(folder/'specs'/f'{i:04}.json',spec)
            listing.append(dict(row,spec_sha=canonical_hash(spec)))
        immutable(folder/'registry.json',dict(cohort_sha=meta['file_sha256'],queue_sha=canonical_hash(listing),
                  count=len(listing),queue=listing,role=role,protocol_sha=file_hash(out/'protocol.json'),
                  artifact_sha256=digest if is_candidate else None))
    return left,right,queue


def extra_receipt(folder,i,digest):
    slot=folder/'slots'/f'{i:04}';spec=read(folder/'specs'/f'{i:04}.json');raw=read(slot/'completed.json')
    from full_native_2000 import prove
    trial=slot/raw['attempt']
    origin=slot/'native_origin.json';ref=read(origin)['original_reference'] if origin.exists() else False
    entry=dict(uid='hm3dv1/'+spec['split']+'/'+spec['scene']+'/'+str(spec['row_index']))
    prove(trial,spec,slot,entry,ref);proof=read(slot/'canonical_completed.json')
    if verify_frozen(trial,spec)!=raw['files'] or spec['step_budget']!=500:raise ValueError('Non-natural evaluation receipt')
    outcome=read(trial/'outcome.json')
    if outcome['truncated_protocol'] or (outcome['steps']<500 and outcome['actions'][-1]!=0):raise ValueError('Unexplained early terminal')
    if digest is not None:
        a=read(trial/'candidate_runtime.json')
        if a['artifact_sha256']!=digest or spec['candidate_artifact_sha256']!=digest or spec['arm']!='frozen_candidate':
            raise ValueError('Missing actual frozen candidate')
        extra=dict(artifact=digest,executed=file_hash(trial/'candidate_runtime.json'),canonical=file_hash(slot/'canonical_completed.json'),
                   method_id=a['method_id'],commit=a['git_commit'])
        immutable(slot/'candidate_completed.json',extra)
    return proof


def fit_evidence(out,digest,expected=None):
    root=out/'fit';result={}
    inputs=[]
    for name,tag in [('baseline',None),('candidate',digest)]:
        p=root/name;extra_receipt(p,0,tag)
        spec,metrics=record(p,0)
        result[name]=dict(source=spec['canonical_episode_sha256'],budget=spec['step_budget'],steps=metrics['steps'],
                          canonical=file_hash(p/'slots/0000/canonical_completed.json'))
        if tag:result[name]['candidate_receipt']=file_hash(p/'slots/0000/candidate_completed.json')
        inputs.append(spec)
    if any(inputs[0][k]!=inputs[1][k] for k in PAIR_FIELDS) or inputs[0]['split']!='train':raise ValueError('Invalid fit integration pair')
    if read(root/'baseline/registry.json')['cohort_sha']!=read(out/'protocol.json')['cohorts']['fit']['file_sha256']:
        raise ValueError('Integration pair is outside the registered fit cohort')
    fit_file=QUEUES/'fit.jsonl'
    if file_hash(fit_file)!=read(out/'protocol.json')['cohorts']['fit']['file_sha256']:raise ValueError('Fit queue changed')
    with fit_file.open() as f:validation_row=json.loads(f.readline())
    if inputs[0]['row_sha256']!=validation_row['row_sha256'] or inputs[0]['scene']!=validation_row['scene'] or inputs[0]['row_index']!=validation_row['row_index']:
        raise ValueError('Integration pair is not the preregistered source-training input')
    if expected is not None and result!=expected:raise ValueError('Previously admitted fit controls changed')
    return result


def schedule(out,role,path,digest):
    artifact_for(path,digest)
    if file_hash(ORIGINAL/'registry.json')!=BASE_REGISTRY or not (ORIGINAL/'slots/0000/canonical_completed.json').is_file():
        raise ValueError('Full native baseline initial natural trajectory has not been admitted')
    if role!='fit':release_checked(out,path,digest)
    root=out/role;root.mkdir(exist_ok=True)
    with (root/'scheduler.lock').open('a') as control:
        fcntl.flock(control,fcntl.LOCK_EX|fcntl.LOCK_NB)
        left,right,queue=setup_role(out,role,path,digest)
        for turn,row in enumerate(queue):
            if (root/'pause.request').exists():return
            i=row['index']; order=[left,right] if turn%2==0 else [right,left]
            for folder in order:
                if folder==ORIGINAL:continue
                slot=folder/'slots'/f'{i:04}'; tag=digest if folder==right else None
                if not (slot/'completed.json').is_file():
                    while True:
                        if (root/'pause.request').exists():return
                        try:
                            for service in SERVICES:resolve_service(service)
                            with socket.create_connection(('127.0.0.1',14181),timeout=5):pass
                            if shutil.disk_usage(out).free<128*2**30:raise OSError('Low disk')
                            break
                        except (RuntimeError,OSError):time.sleep(60)
                    spec=folder/'specs'/f'{i:04}.json'
                    cmd=[sys.executable,'-u',str(Path(__file__).with_name('recoverable_native.py')),str(RUNNER),str(spec),str(slot),str(LOCK),
                         '--gpu','3','--services',*map(str,SERVICES)]
                    env=dict(os.environ,CH4_PAIRED_TRACE='1',CH4_RENDER_PHYSICAL_GPU='2',CH4_NATIVE_VOXEL_MEMORY='0',
                             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
                    env.pop('CH4_INITIAL_FORK',None)
                    logs=folder/'dispatch_logs';logs.mkdir(exist_ok=True)
                    for retry in range(3):
                        launch_log=logs/f'{i:04}_{time.time_ns()}.log'
                        with launch_log.open('xb') as log:status=subprocess.run(cmd,env=env,stdout=log,stderr=log).returncode
                        if not status:break
                        with (root/'preserved_failures.jsonl').open('a') as f:
                            f.write(json.dumps(dict(index=i,variant=folder.name,retry=retry+1,log=str(launch_log),exit_code=status))+'\n')
                        time.sleep(15)
                    if not (slot/'completed.json').is_file():continue
                extra_receipt(folder,i,tag)
                time.sleep(10)
        if role=='fit':
            if not all((p/'slots/0000/canonical_completed.json').exists() for p in (left,right)):
                raise RuntimeError('Training integration pair incomplete; protected evaluation remains closed')
            return
        state=report(out,role,path,digest)
        atomic_json(root/'progress.json',state)


def report(out,role,artifact,digest):
    release_checked(out,artifact,digest)
    left=ORIGINAL if role=='historical_discovery' else out/role/'baseline'
    right=out/role/'candidate'
    a,b=read(left/'registry.json'),read(right/'registry.json')
    meta=read(out/'protocol.json')['cohorts'][role]
    if any(v['cohort_sha']!=meta['file_sha256'] or v['count']!=meta['episodes'] or canonical_hash(v['queue'])!=v['queue_sha'] for v in (a,b)):
        raise ValueError('Pair registries differ from preregistration')
    uid=lambda v:{r['uid']:r['index'] for r in v['queue']}
    ia,ib=uid(a),uid(b)
    if set(ia)!=set(ib) or len(ia)!=meta['episodes']:raise ValueError('Missing or duplicate source identity')
    missing=sum(not ((left/'slots'/f'{i:04}'/'canonical_completed.json').exists() and (right/'slots'/f'{ib[u]:04}'/'candidate_completed.json').exists()) for u,i in ia.items())
    if missing:return dict(state='incomplete',pairs_complete=len(ia)-missing,registered=meta['episodes'])
    pairs=[]
    for u,i in sorted(ia.items()):
        extra_receipt(left,i,None);extra_receipt(right,ib[u],digest)
        sa,x=record(left,i);sb,y=record(right,ib[u])
        if any(sa[k]!=sb[k] for k in PAIR_FIELDS) or sa['arm']!='baseline' or sb['arm']!='frozen_candidate':
            raise ValueError('Unmatched natural terminal pair')
        pairs.append((u,sa['scene'],sa['category'],x,y))
    result=dict(state='complete',artifact=digest,protocol_sha=file_hash(out/'protocol.json'),summary=paired_aggregate(pairs),
                cases=[dict(uid=u,scene=s,target=c,baseline=x,candidate=y) for u,s,c,x,y in pairs])
    immutable(out/role/'complete_paired.json',result);return dict(state='complete',registered=len(ia))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('operation',choices=['register','fit-check','release','run','report']);p.add_argument('out',type=Path)
    p.add_argument('--artifact',type=Path);p.add_argument('--artifact-sha256');p.add_argument('--role',choices=['historical_discovery','heldout'])
    a=p.parse_args();enrollment(a.out)
    if a.operation!='register':
        if a.artifact is None or not a.artifact_sha256:p.error('Frozen artifact manifest and explicit digest required')
        if a.operation=='fit-check':schedule(a.out,'fit',a.artifact,a.artifact_sha256)
        elif a.operation=='release':
            doc=artifact_for(a.artifact,a.artifact_sha256)
            immutable(a.out/'method_release.json',dict(artifact=a.artifact_sha256,git_commit=doc['git_commit'],
                      protocol_sha=file_hash(a.out/'protocol.json'),fit_evidence=fit_evidence(a.out,a.artifact_sha256)))
        elif a.role is None:p.error('Choose a registered evaluation role')
        elif a.operation=='run':schedule(a.out,a.role,a.artifact,a.artifact_sha256)
        else:print(json.dumps(report(a.out,a.role,a.artifact,a.artifact_sha256)))
