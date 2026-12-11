"""Run the registered historical 2,000 with the intact original visualization and all original JPEGs."""
import argparse
from collections import Counter,deque
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from canonical_baseline_queue import BASE,COHORT_SHA,DEPLOY,FIRST,LIVE,LOCK,RUNNER,RUNNER_COMMIT,SERVICES,append,read,runner_fingerprint
from resume_episode import atomic_json,canonical_hash,file_hash,observed,verify_frozen
from service_generation import immutable_hash,resolve_service


PRE=BASE/'ch4_canonical_2000_20261212'
PRE_SHA='abce80ddc3870cea5ed111b7c2b959bb5ed2bf3e445b6a3e6ac9b9019c13170a'
NATIVE=hashlib.sha256(b'native-output').hexdigest()
REFERENCE=LIVE/'canonical_reference01'


def seal(p,value):
    if p.exists():
        if read(p)!=value:raise ValueError('Changed immutable evidence '+str(p))
    else:atomic_json(p,value)


def register(out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'registry.json').exists():raise FileExistsError('Registry already exists')
    if file_hash(PRE/'registry.json')!=PRE_SHA:raise ValueError('Source registration changed')
    previous=read(PRE/'registry.json');queue=[];reference=runner_fingerprint()
    if (previous['cohort_sha']!=COHORT_SHA or previous['count']!=2000 or
        previous['immutable_services']!=immutable_hash(SERVICES) or canonical_hash(previous['queue'])!=previous['queue_sha']):
        raise ValueError('Source identities or model service plan changed')
    (out/'specs').mkdir(exist_ok=True)
    for row in previous['queue']:
        previous_spec=read(PRE/'specs'/f"{row['index']:04d}.json")
        if canonical_hash(previous_spec)!=row['spec_sha']:raise ValueError('Archived row mismatch')
        spec=dict(previous_spec,output_mode='native',adapter_sha256=NATIVE)
        if spec['step_budget']!=500 or spec['runner_commit']!=RUNNER_COMMIT:raise ValueError('Noncanonical historical row')
        seal(out/'specs'/f"{row['index']:04d}.json",spec);queue.append(dict(row,spec_sha=canonical_hash(spec)))
    plan=dict(count=2000,queue=queue,queue_sha=canonical_hash(queue),cohort_sha=COHORT_SHA,original_registry_sha=PRE_SHA,
              immutable_services=immutable_hash(SERVICES),source_commit=RUNNER_COMMIT,script_sha=file_hash(Path(__file__)),
              source=reference,environment_sha=previous['environment_sha'],initial_reference_offsets=list(FIRST),
              output='Native callback unchanged. Every original numbered JPEG retained and hashed. No compact or passive observer.',
              runtime='GPU3 policy/GPU2 rendering, original native ROS-free Habitat actions, seed 100, natural 500 cap.',
              schedule='One share-lock per episode; resume without overwriting, preserve all failed attempts, leave competing tasks running.',
              disk_reserve_gib=128,justification='Active shared volume; pause scheduling below 128 GiB and recheck. Budget planning based on 4247 historical media files.')
    seal(out/'registry.json',plan)


def service_identity():
    q=read(SERVICES[0]/'plan.json')['ports']['qwen'];vision=read(SERVICES[1]/'plan.json')['ports']
    return dict(qwen_snapshot=Path(q['model']).resolve().name,qwen_launch_sha=q['launch_source'],
                vision={name:[v['module_sha'],v['weight_sha']] for name,v in sorted(vision.items())})


def jpeg_manifest(folder,steps,slot):
    path=slot/'native_frames.json'
    jpgs=list((folder/'merge_images').glob('*/*.jpg'))
    if len({p.parent for p in jpgs})!=1 or sorted(int(p.stem) for p in jpgs)!=list(range(steps)):
        raise ValueError('Native collage output incomplete')
    rows=[]
    for p in sorted(jpgs,key=lambda q:int(q.stem)):
        raw=p.read_bytes()
        if raw[:2]!=b'\xff\xd8' or raw[-2:]!=b'\xff\xd9':raise ValueError('Truncated JPEG')
        rows.append(dict(step=int(p.stem),file=str(p.relative_to(folder)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    seal(path,rows)
    return path


def lines(p):return [json.loads(s) for s in p.read_bytes().splitlines()]


def prove(folder,spec,slot,record,ref=False):
    import yaml
    files=verify_frozen(folder,spec)
    launch=read(folder/'launch.json');result=read(folder/'outcome.json');ident=read(folder/'identity.json')
    selected=read(folder/'selected_live.json')
    if spec['output_mode']!='native' or spec['adapter_sha256']!=NATIVE or (folder/'failed_requests.jsonl').exists() or (
        selected['goal_views_sha']!=ident['goal_views_sha'] or selected['start_position']!=ident['start_position'] or selected['start_rotation']!=ident['start_rotation'] or
        yaml.safe_load((folder/'hydra/.hydra/config.yaml').read_text())['habitat']['seed']!=spec['seed']):raise ValueError('Source, environment or output mode mismatch')
    if launch['gpu']!=3 or launch['render_gpu']!='2' or launch['ports']!={'YOLOV7_PORT':'17661','GROUNDING_DINO_PORT':'14181','SAM_PORT':'17662','OPENAI_BASE_URL':'http://127.0.0.1:17660/v1'}:raise ValueError('Native execution devices or services differ')
    if ref:
        wave=read(folder.parents[1]/'wave.json')
        if not(wave['paired_request_seeds'] and wave['slabbed_lookup'] and wave['cohort_sha']==COHORT_SHA and wave['arms']==['baseline'] and wave['service_identity']==service_identity() and
               wave['policy_gpu']==3 and wave['render_gpu']=='2' and wave['code']==RUNNER_COMMIT and wave['default_native_step_limit']==500):raise ValueError('Referenced baseline protocol does not match')
        rec=read(folder/'record.json')
        if rec['row_sha256']!=spec['row_sha256'] or rec['seed']!=100 or rec['status']!='complete' or rec['uid']!=record['uid']:raise ValueError('Referenced trial identity/seed mismatch')
        if launch['cmd'][2:]!=[str(RUNNER),'worker',str(folder),'baseline','500']:raise ValueError('Different native worker')
    else:
        counters=read(folder/'output_counters.json')
        if counters!={'mode':'native','collage_writes_suppressed':0}:raise ValueError('A non-native output path was used')
    gps=lines(folder/'prefix.jsonl');draws=lines(folder/'draws.jsonl');seen=Counter()
    if len(gps)!=result['steps'] or [x['t'] for x in gps]!=list(range(len(gps))) or [x['action'] for x in gps]!=result['actions'] or any(set(x['pre'])!={'rgb','depth','gps','compass'} for x in gps):raise ValueError('Original observation/action prefix mismatch')
    if result['truncated_protocol'] or (len(gps)<500 and result['actions'][-1]!=0):raise ValueError('Non-natural terminal')
    for d in draws:
        key=d['request'];idx=seen[key];expected=int.from_bytes(hashlib.sha256(f"{ident['episode_sha256']}/100/{key}/{idx}".encode()).digest()[:4],'big')>>1
        if d['occurrence']!=idx or d['seed']!=expected:raise ValueError('Request pairing differs')
        seen[key]+=1
    jpeg=jpeg_manifest(folder,len(gps),slot)
    additional={name:file_hash(folder/name) for name in ('prefix.jsonl','draws.jsonl','selected_live.json','voxel_equivalence.jsonl')}
    slotref=slot/'native_origin.json';seal(slotref,dict(folder=str(folder),original_reference=ref,frames_manifest_sha256=file_hash(jpeg),
                              source_wave_sha256=file_hash(folder.parents[1]/'wave.json') if ref else None))
    # Archived references are read-only. Their original absolute directory is legal in a receipt and all image paths stay original.
    attempt=str(folder) if ref else folder.name
    seal(slot/'completed.json',dict(spec_sha256=canonical_hash(spec),attempt=attempt,files=files,observed_runtime=observed(spec)))
    seal(slot/'canonical_completed.json',dict(spec_sha=canonical_hash(spec),attempt=attempt,additional_files=additional,steps=len(gps),draws=len(draws),
              native_metrics=result['metrics']['metrics'],action_sha=result['action_sha256'],action_mode_sha=result['action_mode_sha256']))


def run(out):
    plan=read(out/'registry.json');queue=plan['queue'];done=set();tries=Counter()
    if plan['script_sha']!=file_hash(Path(__file__)) or canonical_hash(queue)!=plan['queue_sha'] or plan['source']!=runner_fingerprint() or plan['immutable_services']!=immutable_hash(SERVICES):
        raise ValueError('Frozen runner, resource plan or cohort changed')
    with (out/'supervisor.lock').open('a') as supervisor:
        fcntl.flock(supervisor,fcntl.LOCK_EX|fcntl.LOCK_NB)
        append(out/'supervisor.jsonl',dict(event='start',pid=os.getpid(),registry=file_hash(out/'registry.json')))
        for entry in queue:
            slot=out/'slots'/f"{entry['index']:04d}"
            if (slot/'canonical_completed.json').exists():
                spec=read(out/'specs'/f"{entry['index']:04d}.json");origin=read(slot/'native_origin.json')
                prove(Path(origin['folder']),spec,slot,entry,origin['original_reference']);done.add(entry['index'])
        pending=deque(e for e in queue if e['index'] not in done)
        while pending:
            if (out/'pause.request').exists():return
            entry=pending.popleft();i=entry['index'];specpath=out/'specs'/f'{i:04d}.json';spec=read(specpath)
            if canonical_hash(spec)!=entry['spec_sha']:raise ValueError('Source row specification changed')
            slot=out/'slots'/f'{i:04d}';slot.mkdir(parents=True,exist_ok=True);archive=None
            if i in FIRST:
                for p in sorted((REFERENCE/f'row_{i:04d}').glob('*/attempt_*/record.json')):
                    if read(p).get('status')=='complete':archive=p.parent
            if archive:
                prove(archive,spec,slot,entry,True)
            else:
                try:
                    [resolve_service(p) for p in SERVICES]
                    with socket.create_connection(('127.0.0.1',14181),timeout=5):pass
                    if shutil.disk_usage(out).free<plan['disk_reserve_gib']*2**30:raise OSError('Shared disk reserve reached')
                except (OSError,RuntimeError) as exc:
                    append(out/'supervisor.jsonl',dict(event='resource_wait',message=str(exc)));pending.appendleft(entry);time.sleep(45);continue
                # The original reference controller also owns rows 9 and 34. Defer their first main-queue visit once, so a healthy copy can finish without duplicate work.
                if i in FIRST[1:] and tries[i]==0 and len(pending)>3:
                    tries[i]+=1;pending.append(entry);continue
                logs=out/'dispatch_logs';logs.mkdir(exist_ok=True);log=logs/f'{i:04d}_{time.time_ns()}.log'
                cmd=[sys.executable,'-u',str(Path(__file__).with_name('recoverable_native.py')),str(RUNNER),str(specpath),str(slot),str(LOCK),'--gpu','3','--services',*map(str,SERVICES)]
                env=dict(os.environ,CH4_PAIRED_TRACE='1',CH4_RENDER_PHYSICAL_GPU='2',CH4_NATIVE_VOXEL_MEMORY='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
                env.pop('CH4_INITIAL_FORK',None)
                append(out/'supervisor.jsonl',dict(event='queued_gpu',index=i,uid=entry['uid'],log=str(log)))
                with log.open('xb') as writer:status=subprocess.run(cmd,env=env,stdout=writer,stderr=subprocess.STDOUT).returncode
                if status:
                    tries[i]+=1;append(out/'supervisor.jsonl',dict(event='failed_preserved',index=i,error=log.read_text(errors='replace')[-900:],attempt=tries[i]))
                    if tries[i]<3:pending.append(entry)
                    continue
                receipt=read(slot/'completed.json');prove(slot/receipt['attempt'],spec,slot,entry)
            done.add(i);proof=read(slot/'canonical_completed.json')
            append(out/'supervisor.jsonl',dict(event='canonical_completed',index=i,uid=entry['uid'],steps=proof['steps'],source='verified_original' if archive else 'new',count=len(done)))
            atomic_json(out/'progress.json',dict(registered=len(queue),completed=len(done),indices=sorted(done),pending=len(queue)-len(done)))
            if not archive:time.sleep(10)
        if len(done)==len(queue):atomic_json(out/'complete.json',dict(count=len(done),registry_sha=file_hash(out/'registry.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('op',choices=('register','run'));p.add_argument('dir',type=Path)
    args=p.parse_args();(register if args.op=='register' else run)(args.dir)