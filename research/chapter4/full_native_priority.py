"""Bring a fixed subset of the 2,000 full-native jobs forward without changing specs or duplicating their slots."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from full_native_2000 import BASE,LOCK,RUNNER,SERVICES,append,canonical_hash,file_hash,prove,read,resolve_service,seal


REGISTRY='ca0da4c8b2f94f15b1e628e9b76854e3a1c6db36c8532af8f3bd07234eb7bd89'


def main(out):
    root=BASE/'ch4_native_2000_20261212_a';out.mkdir(parents=True,exist_ok=True)
    if file_hash(root/'registry.json')!=REGISTRY:raise ValueError('Genuine native cohort changed')
    queue=read(root/'registry.json')['queue'];lookup={r['historical_uid']:r for r in queue}
    requests=['XB4GS9ShBRE:75','mv2HUxq3B53:19','zt1RVoi7PcG:31']
    jobs=[lookup[key] for key in requests]
    plan=dict(registry=REGISTRY,selection='Three previously requested historical discovery pairs; unchanged source specs, source slot, native renderer and scheduler lock. No independent data.',jobs=jobs,
              code=file_hash(Path(__file__)),executor=file_hash(Path(__file__).with_name('recoverable_native.py')),output='all native archives')
    seal(out/'plan.json',plan)
    env=dict(os.environ,CH4_PAIRED_TRACE='1',CH4_RENDER_PHYSICAL_GPU='2',CH4_NATIVE_VOXEL_MEMORY='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    env.pop('CH4_INITIAL_FORK',None)
    with (out/'job.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for job in jobs:
            i=job['index'];specfile=root/'specs'/f'{i:04d}.json';spec=read(specfile);slot=root/'slots'/f'{i:04d}'
            if canonical_hash(spec)!=job['spec_sha']:raise ValueError('Frozen row mismatch')
            attempts=0
            while not (slot/'completed.json').is_file() and attempts<3:
                if (root/'pause.request').exists():return
                try:
                    [resolve_service(s) for s in SERVICES]
                    with socket.create_connection(('127.0.0.1',14181),timeout=4):pass
                    if shutil.disk_usage(root).free<128*2**30:raise OSError('Shared disk reserve')
                except (OSError,RuntimeError):time.sleep(45);continue
                cmd=[sys.executable,'-u',str(Path(__file__).with_name('recoverable_native.py')),str(RUNNER),str(specfile),str(slot),str(LOCK),'--gpu','3','--services',*map(str,SERVICES)]
                log=out/f'{i:04d}_{time.time_ns()}.log';append(out/'events.jsonl',dict(event='queued',index=i,log=str(log)))
                with log.open('xb') as f:status=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
                if status:attempts+=1;append(out/'events.jsonl',dict(event='preserved_failure',index=i,status=status,log=str(log)))
                time.sleep(10)
            if not (slot/'completed.json').is_file():continue
            receipt=read(slot/'completed.json');prove(slot/receipt['attempt'],spec,slot,job)
            append(out/'events.jsonl',dict(event='verified',index=i,receipt=file_hash(slot/'canonical_completed.json')))
        seal(out/'finished.json',dict(per_index={j['index']:(root/'slots'/f"{j['index']:04d}"/'canonical_completed.json').exists() for j in jobs}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);main(p.parse_args().out)