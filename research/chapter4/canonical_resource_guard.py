"""Monitor real scheduler demand and restart an expired matching service lease only on its original devices."""
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from resume_episode import atomic_json, file_hash
from service_generation import resolve_service


def read(p):
    return json.loads(p.read_bytes())


def lock_snapshot(lock):
    inode=':'+str(lock.stat().st_ino)
    entries=[]
    for line in Path('/proc/locks').read_text().splitlines():
        tokens=line.split()
        if not any(v.endswith(inode) for v in tokens) or 'WRITE' not in tokens:continue
        pid=int(tokens[tokens.index('WRITE')+1])
        try:args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        except FileNotFoundError:continue
        script=next((Path(a.decode()).name for a in args if a.endswith(b'.py')),None)
        entries.append(dict(pid=pid,role='waiting' if '->' in tokens else 'owner',script=script))
    return entries


def existing(plan):
    try:
        found=resolve_service(plan)
    except (RuntimeError,OSError):
        return None
    config=read(found/'plan.json')
    return dict(folder=str(found),lease_until=config['start']+config['lease_s'])


def main(a):
    from canonical_baseline_queue import LOCK,LIVE,SERVICES
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'monitor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        registry=a.baseline/'registry.json'; digest=file_hash(registry)
        full_native=digest=='ca0da4c8b2f94f15b1e628e9b76854e3a1c6db36c8532af8f3bd07234eb7bd89'
        if not full_native and digest!='abce80ddc3870cea5ed111b7c2b959bb5ed2bf3e445b6a3e6ac9b9019c13170a':raise ValueError('Wrong historical registry')
        if full_native:
            from full_native_2000 import FIRST,REFERENCE,prove
            ref_rows={r['index']:r for r in read(registry)['queue'] if r['index'] in FIRST}
        deployed=a.renewal_dir/'continue_fit.py'
        services=a.renewal_dir/'services.py'
        source_commit=subprocess.check_output(['git','-C',str(a.renewal_dir),'rev-parse','HEAD'],text=True).strip()
        if not source_commit.startswith('2c55605'):raise ValueError('Unregistered service code')
        payload=dict(registry_sha=digest,renewal_source=str(deployed),renewal_sha=file_hash(deployed),services_sha=file_hash(services),
                     work='Read OS locks, disk, model identity. Existing fit supervisor is given 5 minutes before fallback on demand. No stop or preemption.',
                     service_seconds=43200,original_min_free_mib={'qwen_gpu2':21900,'vision_gpu1':3800},gpu3_lock=str(LOCK))
        plan=a.out/'plan.json'
        if plan.exists() and read(plan)!=payload:raise ValueError('Resource plan changed')
        if not plan.exists():atomic_json(plan,payload)
        sys.path.insert(0,str(a.renewal_dir))
        from continue_fit import lease
        attempts={};missing={};last=None
        while True:
            core=a.baseline/'canonical_gate/comparison.json';prior=LIVE.parent/'ch4_baseline_output_20261212_a/fit32_pair_b/comparison.json'
            active=not (a.baseline/'complete.json').exists() and (full_native or not (core.exists() and read(core).get('passed') is False))
            if full_native:
                for i,entry in ref_rows.items():
                    slot=a.baseline/'slots'/f'{i:04d}'
                    if (slot/'canonical_completed.json').exists():continue
                    for path in sorted((REFERENCE/f'row_{i:04d}').glob('*/attempt_*/record.json')):
                        if read(path).get('status')=='complete':
                            slot.mkdir(exist_ok=True,parents=True)
                            with (slot/'slot.lock').open('a') as slot_lock:
                                fcntl.flock(slot_lock,fcntl.LOCK_EX)
                                if not (slot/'canonical_completed.json').exists():prove(path.parent,read(a.baseline/'specs'/f'{i:04d}.json'),slot,entry,True)
            elif prior.exists():
                t=read(prior)
                active=active and all(t['native'][k]==t['compact'][k] for k in ('action_sha256','action_mode_sha256','metrics','steps','reviews','state_hash'))
            if not active:return
            if (a.out/'stop.request').exists():return
            now=time.time()
            locks=lock_snapshot(LOCK)
            owners=lock_snapshot(a.baseline/'supervisor.lock')
            models={kind:existing(path) for kind,path in zip(['qwen','vision'],SERVICES)}
            disk=shutil.disk_usage(a.baseline).free
            status=dict(epoch=now,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),queue=locks,services=models,
                        free_disk_gib=round(disk/2**30,2),native_full_output=full_native,compact32=prior.is_file() and all(read(prior)['native'][k]==read(prior)['compact'][k] for k in ('action_sha256','action_mode_sha256','metrics','steps','reviews','state_hash')),canonical56=core.is_file() and read(core).get('passed',False),
                        passive56=(a.baseline/'passive_gate/comparison.json').is_file(),
                        production_count=len(list((a.baseline/'slots').glob('*/canonical_completed.json'))),
                        passive_count=len(list((a.baseline/'slots').glob('*/passive_completed.json'))),
                        resource_pause=(a.baseline/'pause.request').exists(),canonical_supervisor=owners)
            atomic_json(a.out/'state.json',status)
            signature=(tuple((e['pid'],e['role']) for e in locks),tuple(v['folder'] if v else None for v in models.values()),
                       status['compact32'],status['canonical56'],status['passive56'],status['production_count'],status['resource_pause'])
            if signature!=last:
                with (a.out/'transitions.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
                last=signature
            if owners and not status['resource_pause'] and disk>=(128 if full_native else 12)*2**30:
                for kind,path in zip(['qwen','vision'],SERVICES):
                    if models[kind]:
                        missing.pop(kind,None);continue
                    missing.setdefault(kind,now)
                    if now-missing[kind]<300 or now-attempts.get(kind,0)<300:continue
                    attempts[kind]=now
                    # Shared service ports, free thresholds, checks of the external DINO and
                    # pending generations are enforced by the original service supervisor.
                    try:
                        folder=lease(LIVE,a.out,services,kind,path)
                        if folder and resolve_service(path)!=folder:raise ValueError('Lease identity is not the frozen service')
                        result=str(folder) if folder else 'waiting for original device or port'
                    except (OSError,RuntimeError,TimeoutError) as e:
                        result=str(e)
                    with (a.out/'renewal_events.jsonl').open('a') as f:
                        f.write(json.dumps(dict(epoch=now,kind=kind,result=result))+'\n')
            time.sleep(45)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['baseline','out','renewal_dir']:p.add_argument(k,type=Path)
    main(p.parse_args())
