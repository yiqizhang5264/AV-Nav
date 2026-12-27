"""Replay recorded actions only; never call a policy or pass labels into a model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research')


def main(folder, dest):
    cases=[r for c in sorted(folder.glob('lane*/cohort.json')) for r in json.loads(c.read_bytes())['rows']]
    assert len(cases)==len({r['uid'] for r in cases})==39
    dest.mkdir(exist_ok=False)
    started=time.monotonic()
    for r in sorted(cases,key=lambda r:r['index']!=1521):
        while time.monotonic()-started<1200:
            s=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                       '--format=csv,noheader,nounits'],text=True)
            gpu=[(u,-free,k) for k,free,u in (map(int,line.split(',')) for line in s.splitlines())
                 if k in (0,3) and free>=16000]
            if gpu:break
            time.sleep(10)
        else:
            raise TimeoutError('resource or time guard')
        key='%04d'%r['index']
        ep=Path(r['files'][0]).parents[1]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(min(gpu)[2]),OPENBLAS_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',HABITAT_SIM_LOG='quiet',MAGNUM_LOG='quiet')
        with (dest/(key+'.log')).open('xb') as f:
            result=subprocess.run([sys.executable,'-Bu','scripts/ch4_review_semantics.py',str(ROOT),str(ep),
                                   str(dest/(key+'.json')),'--last-review-only'],env=env,stdout=f,
                                  stderr=subprocess.STDOUT,timeout=120)
        print(key,r['uid'],min(gpu),result.returncode,flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
