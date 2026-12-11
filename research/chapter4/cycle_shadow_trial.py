"""One targeted full-precision shadow prefix after the primary canonical queue is underway."""
import argparse
import atexit
import csv
import fcntl
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from resume_episode import atomic_json,file_hash
from service_generation import resolve_service,immutable_hash


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def worker(native,dst,arm,cap):
    original=load(native,'exact_source_pair')
    run=original.runpy.run_module
    def start(name,*args,**kw):
        if name=='vlfm.run':
            sidecar=load(Path(__file__).with_name('frontier_acyclic_shadow.py'),'passive_cycle_shadow')
            atexit.register(sidecar.install(dst))
        return run(name,*args,**kw)
    original.runpy.run_module=start
    original.worker(dst,arm,cap)


def report(dst,prior,controls):
    out=json.loads((dst/'outcome.json').read_bytes()); events=[json.loads(l) for l in (dst/'exact_cycles.jsonl').read_bytes().splitlines()]
    checks=[v for v in events if v['operation']=='check'];adds=[v for v in events if v['operation']=='add']
    actions=out['actions']; originals=prior['actions'][:len(actions)]
    first=next((i for i,(a,b) in enumerate(zip(actions,originals)) if a!=b),None)
    frames=sorted((dst/'merge_images').glob('*/*.jpg'),key=lambda p:int(p.stem))
    equality=[file_hash(p)==file_hash(Path(prior['image_dir'])/p.name) for p in frames]
    controls.update(steps=len(actions),native_checks=len(checks),actual_rejections=sum(v['native_result'] for v in checks),
                    same_precision_repeats_at_actual_checks=sum(bool(v['shadow_matches']) for v in checks),
                    additions=len(adds),retained_without_check=sum(not v['original_checks'] for v in adds),
                    local_different_goal=[v['t'] for v in adds if v['different_next_goal']],
                    exact_matches_in_any_rank=sum(any(v['all_candidate_prior_exact']) for v in adds),
                    original_action_prefix=len(actions) if first is None else first,
                    historical_first_different_action=first,original_jpegs_equal=sum(equality),available_jpegs=len(frames),
                    event_sha=file_hash(dst/'exact_cycles.jsonl'),outcome_sha=file_hash(dst/'outcome.json'))
    return controls


def trial(base,out):
    from canonical_baseline_queue import LIVE,LOCK,RUNNER,ROOT,SERVICES
    uid='mv2HUxq3B53:96';cap=52
    timeline=ROOT/'diagnostics/module_events_02/timeline.jsonl.gz'
    master=ROOT/'data/episode_master_index.csv'
    with master.open() as f:m=next(e for e in csv.DictReader(f) if e['episode_uid']==uid)
    with gzip.open(timeline,'rt') as f:
        original=next(json.loads(line) for line in f if json.loads(line)['episode_uid']==uid)
    prior=dict(actions=[v['action'] for v in original['rows']],image_dir=m['image_dir'],stdout=m['stdout_path'])
    out.mkdir(exist_ok=True,parents=True)
    native_only=base.name=="ch4_native_2000_20261212_a"
    if native_only and file_hash(base/"registry.json")!="ca0da4c8b2f94f15b1e628e9b76854e3a1c6db36c8532af8f3bd07234eb7bd89":raise ValueError("Unknown full-output baseline registry")
    plan=dict(uid=uid,split='val historical discovery subset',row_index=96,budget=cap,
              selector='Previously documented t38–45 spatial oscillation; mechanism probe only, no prevalence or efficacy estimate.',
              canonical=file_hash(RUNNER),observer=file_hash(Path(__file__).with_name('frontier_acyclic_shadow.py')),
              matched_model_lease=immutable_hash(SERVICES),master_sha=file_hash(master),timeline_sha=file_hash(timeline),
              timing=('Full native production started; enter normal GPU queue after its first genuinely new dispatch and archived first completion.' if native_only else 'Wait for first original 2000 completion, canonical56, and passive gate outcome. Enqueue one shared-GPU turn, after any existing waiters.'),
              settings=dict(physical_policy_gpu=3,render_gpu=2,seed=100,paired_requests=True,voxel='bounded',output='native'))
    if (out/'plan.json').exists():
        if json.loads((out/'plan.json').read_bytes())!=plan:raise ValueError('Targeted shadow registration differs')
    else:atomic_json(out/'plan.json',plan)
    if (out/'summary.json').exists():return
    if native_only:
        while not (base/'slots/0000/canonical_completed.json').is_file() or not (base/'dispatch_logs').is_dir():time.sleep(45)
        controls=dict(full_native_registry=file_hash(base/'registry.json'),original_first_complete=file_hash(base/'slots/0000/canonical_completed.json'),
                      source_earlier_failed_compact=True,open_loop_shadow_only=True)
    else:
        while not (base/'passive_gate/comparison.json').is_file() or not any((base/'slots').glob('*/canonical_completed.json')):
            override=base/'canonical_gate/comparison.json'
            if override.is_file() and json.loads(override.read_bytes()).get('passed') is False:
                return
            time.sleep(45)
        controls=dict(prior_canonical=file_hash(base/'canonical_gate/comparison.json'),
                      prior_passive=file_hash(base/'passive_gate/comparison.json'),open_loop_shadow_only=True)
    for i in range(1,4):
        dst=out/f'attempt_{i:03}'
        if dst.exists():continue
        while True:
            try:leases=[resolve_service(p) for p in SERVICES];break
            except (RuntimeError,OSError):time.sleep(45)
        with LOCK.open('r+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            leases=[resolve_service(p) for p in SERVICES]
            for p in leases:os.environ.update(json.loads((p/'ready.json').read_bytes())['env'])
            os.environ.update(CH4_PAIRED_TRACE='1',CH4_RENDER_PHYSICAL_GPU='2',CH4_NATIVE_VOXEL_MEMORY='0',OPENAI_API_KEY='local',
                              OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            os.environ.pop('CH4_INITIAL_FORK',None)
            runner=load(RUNNER,'controlled_canonical')
            native=subprocess.run
            def redirect(cmd,*a,**kw):
                if isinstance(cmd,list) and len(cmd)>5 and cmd[2:4]==[str(RUNNER),'worker']:
                    cmd=[*cmd[:2],str(Path(__file__).resolve()),'worker',str(RUNNER),*cmd[4:]]
                    atomic_json(dst/'shadow_launch.json',dict(actual=cmd,services=[str(p) for p in leases]))
                return native(cmd,*a,**kw)
            subprocess.run=redirect
            try:runner.run_arm(dst,'mv2HUxq3B53',96,'val','baseline',cap,3)
            except (subprocess.CalledProcessError,RuntimeError):continue
            finally:subprocess.run=native
        atomic_json(out/'summary.json',report(dst,prior,controls));return
    raise RuntimeError('Three preserved targeted attempts failed')


if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],int(sys.argv[5]))
    else:
        ap=argparse.ArgumentParser(description=__doc__)
        ap.add_argument('baseline',type=Path);ap.add_argument('out',type=Path)
        a=ap.parse_args();trial(a.baseline,a.out)
