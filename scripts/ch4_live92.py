"""Run the verified folder roster from reset. No policy edits, response cache or trial selection.

Start in a dedicated checkout on the server. Each slot owns its chat and vision
processes. Only retry failed executions, never terminal navigation failures.
"""
import argparse
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess as sp
import sys
import threading
import time
import traceback

from ch4_live92_metrics import collect, ORIGINAL, LATEST, LATEST_SHA

AV=Path('/home/zyq/AV-Nav')
SPECS=AV/'runs/ch4_canonical_2000_20261212/specs'
COMMIT='683d46a09ef006cd7d0cae89ff012063883b058a'
POLICY=AV/'runs/worktrees/axis90-683d46a'
HOOK=ORIGINAL
RECONCILE_COMMIT='fb577fc2da8c146b4555735e0ab5a5a65a805f4b'
RECONCILE_POLICY=AV/'runs/worktrees/axis90-live92-fb577fc'
HARNESS=AV/'runs/worktrees/ch4-p02-split-2c75afd/research/chapter4'
QREF=AV/'runs/ch4_evidence_guard_20261220a/chat01/plan.json'
MIRROR=AV/'runs/ch4_assoc_20261219a/cpu_mirror'
ROSTER='d8a95d5c2966658483ca39623509a6926d01efca358a4b3be7c85fbbb13c7ecf'
PY='/home/zyq/miniconda3/envs/vlfm/bin/python'
ENV=dict(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
    CUDA_DEVICE_ORDER='PCI_BUS_ID',MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',
    PYTHONDONTWRITEBYTECODE='1',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',
    CH4_FRAMING='stable_route',CH4_SAM2_BATCH='16',CH4_OA_GPU='auto',
    CH4_INITIAL_CAPACITY='1000000',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
LEASE=12*3600


def read(p):
    return json.loads(p.read_bytes())


def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=1,allow_nan=False)


def require(ok,why):
    if not ok:raise ValueError(why)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def head(root):
    return sp.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()


def check_spec(row):
    f=SPECS/row['spec']
    require(f.name==f"{int(row['global_index']):04d}.json" and sha(f)==row['spec_sha256'],'spec digest')
    d=read(f)
    require(f"{d['scene']}:{d['row_index']}"==row['episode_uid'] and d['category']==row['target_category']
            and d['canonical_episode_sha256']==row['canonical_sha256'] and d['shard_sha256']==row['shard_sha256']
            and d['row_sha256']==row['dataset_row_sha256'] and d['policy_sha256']==row['active_policy_sha256']
            and d['seed']==100 and d['step_budget']==500 and d['initial_fork'] is None,'wrong episode')
    return f


def inventory(root):
    f=root/'inventory/roster.csv'
    require(sha(f)==ROSTER,'folder inventory hash')
    with f.open(encoding='utf-8-sig') as inp: rows=list(csv.DictReader(inp))
    require(len({r['episode_uid'] for r in rows})==len(rows)==92 and
            Counter(r['failure_reason'] for r in rows)=={'false_negative':80,'bad_stop_true_positive':12},'roster')
    for r in rows:check_spec(r)
    return sorted(rows,key=lambda r:(-int(r['pilot']),int(r['global_index'])))


def pair_port(pool=range(18000,30000,3)):
    for port in random.SystemRandom().sample(pool,150):
        try:
            with socket.socket() as a,socket.socket() as b:
                a.bind(('127.0.0.1',port+1))
                b.bind(('127.0.0.1',port+2))
                return port
        except OSError:pass
    raise RuntimeError('no adjacent ports')


def launch(cmd,env,log):
    with log.open('xb') as out:
        return sp.Popen(list(map(str,cmd)),env=env,cwd=POLICY,stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT)


def terminal_evidence(run):
    # Habitat opens an empty final_result.txt at reset, including on OOM exits.
    if any((run/name).exists() for name in ('executed.json','outcome.json')):
        return True
    result=run/'final_result.txt'
    if result.exists() and result.stat().st_size:
        return True
    trace=run/'prefix.jsonl'
    if not trace.exists():
        return False
    steps=trace.read_bytes().splitlines()
    if len(steps)>=500:
        return True
    try:
        return any(json.loads(s)['action']==0 for s in steps)
    except (ValueError,KeyError,TypeError):
        return True  # ambiguous tail: inspect rather than risk rerunning a STOP


class Slot:
    def vision_base(self):
        return pair_port()

    def __init__(self,root,gpu):
        self.gpu=gpu
        self.root=root
        self.procs={}
        self.env={k:v for k,v in os.environ.items() if not k.startswith('CH4_')}
        self.env.update(ENV,CUDA_VISIBLE_DEVICES=str(gpu))

    def stop(self):
        # The vision launcher releases only the processes it started.
        for folder in self.procs:
            if folder.is_dir():(folder/'release.request').touch()
        for folder,p in self.procs.items():
            try:p.wait(timeout=80)
            except sp.TimeoutExpired:
                if folder==self.chat:
                    p.terminate()
                    p.wait(timeout=30)
                else:
                    (folder/'release.request').touch()
                    p.wait(timeout=620)
        self.procs={}

    def ready(self):
        if self.procs and time.time()-self.start<LEASE-3*3600 and all(
                p.poll() is None for p in self.procs.values()):return
        self.stop()
        self.start=time.time()
        path=self.root/'services'/f'gpu{self.gpu}_{time.time_ns()}'
        path.mkdir(parents=True)
        self.chat,self.vision=path/'qwen',path/'vision'
        ref=read(QREF)
        # The frozen vision services use an older torch than the policy runtime.
        # Keep the policy allocator setting local to the Habitat process tree.
        service_env={k:v for k,v in self.env.items() if k!='PYTORCH_CUDA_ALLOC_CONF'}
        qenv=dict(service_env,PYTHONPATH=str(MIRROR),CUDA_VISIBLE_DEVICES='',
                  OMP_NUM_THREADS='16',MKL_NUM_THREADS='16')
        self.procs[self.chat]=launch(['timeout','--kill-after=20',str(LEASE),ref['python'],'-Bu',
                   'scripts/ch4_local_chat.py',self.chat,ref['model']],qenv,path/'qwen.log')
        self.procs[self.vision]=launch([PY,'-Bu',HARNESS/'services.py',self.vision,'--kind','vision',
            '--base',self.vision_base(),'--qgpu',0 if self.gpu else 2,'--vision-gpu',self.gpu,
            '--seconds',LEASE],service_env,path/'vision.log')
        write(path/'pids.json',{k.name:v.pid for k,v in self.procs.items()})
        while time.time()-self.start<660:
            require(all(p.poll() is None for p in self.procs.values()),'service startup exit')
            if all((f/'ready.json').is_file() for f in self.procs):
                plan=read(self.chat/'plan.json')
                require(all(ref[k]==plan[k] for k in ('model','python','script','dtype','backend','threads','packages')),
                        'chat settings changed')
                return
            time.sleep(3)
        raise TimeoutError('local service initialization')

    def attempt(self,row,dst):
        uid=row['episode_uid']
        spec=check_spec(row)
        require(head(POLICY)==COMMIT,'checkout moved')
        first=1+max([0]+[int(p.stem[5:]) for p in self.chat.glob('call_*.json')])
        run=dst/'run'
        cmd=[PY,'-Bu','scripts/ch4_single_env.py',run,'--spec',spec,'--services',self.chat,
             '--vision-services',self.vision,'--gpu',self.gpu,'--voxel','.15','--hook',HOOK]
        write(dst/'launch.json',dict(uid=uid,gpu=self.gpu,t=time.time(),cmd=list(map(str,cmd)),
              chat=str(self.chat),vision=str(self.vision),first_call=first,commit=COMMIT))
        proc=launch(cmd,self.env,dst/'launch.log')
        write(dst/'pid.json',dict(pid=proc.pid))
        code=proc.wait()
        write(dst/'exit.json',dict(t=time.time(),code=code))
        require(not code,'worker exit '+str(code))
        result=collect(run,row,COMMIT,self.chat,first,expected_hook=HOOK)
        result.update(path=str(run),gpu=self.gpu,global_index=int(row['global_index']),
                      category=row['target_category'],source_tag=row['failure_reason'],
                      baseline_policy_diff=int(row['policy_diff']))
        write(dst/'verified.json',result)
        return result


class Batch:
    slot_type=Slot

    def resources(self,slot,free):
        return (free>=(11500 if not slot.procs else 8500) and
                shutil.disk_usage(self.root).free>=40*2**30 and services.ready(14181,'gdino'))

    def extra_status(self,rows,stage):
        return {}

    def __init__(self,root,rows,gpus):
        self.root=root
        self.todo=deque(rows)
        self.total=len(self.todo)
        self.previous=None
        self.prior_attempts={}
        self.live={}
        self.results={}
        self.unresolved={}
        self.lock=threading.Lock()
        self.gpus=gpus

    def event(self,gpu,stage,**details):
        obj=dict(t=time.time(),gpu=gpu,stage=stage,**details)
        print(json.dumps(obj,ensure_ascii=False),flush=True)
        self.live[gpu]=obj
        with (self.root/'events.jsonl').open('a') as f:f.write(json.dumps(obj)+'\n')
        rows=list(self.results.values())
        status=dict(updated=time.time(),total=self.total,verified=len(rows),success=sum(r['success'] for r in rows),
                    pending=len(self.todo),workers=self.live,unresolved=self.unresolved,
                    groups=dict(Counter(r['source_tag'] for r in rows)))
        if self.previous is not None:
            status.update(previous=self.previous,side_unknown_fraction=0.005,
                          overall_verified=self.previous['verified']+len(rows),
                          overall_total=self.previous['verified']+self.total)
        if HOOK==LATEST:
            status.update(hook=HOOK,with_contradictions=sum(r['contradictions']>0 for r in rows),
                          switched_episodes=sum(r['switches']>0 for r in rows),
                          switched_successes=sum(r['success'] for r in rows if r['switches']))
        status.update(self.extra_status(rows,stage))
        tmp=self.root/'progress.tmp'
        tmp.write_text(json.dumps(status,indent=1))
        tmp.replace(self.root/'progress.json')

    def work(self,gpu):
        slot=self.slot_type(self.root,gpu)
        failures=0
        row=None
        try:
            while True:
                with self.lock:
                    if not self.todo:break
                try:
                    free=services.free(slot.gpu)
                    if not self.resources(slot,free):
                        with self.lock:self.event(gpu,'waiting_resources',free_mib=free)
                        if slot.procs and time.time()-slot.start>LEASE-3*3600:slot.stop()
                        time.sleep(60)
                        continue
                    if not slot.procs:
                        with self.lock:self.event(gpu,'starting_services',free_mib=free)
                    if not self.admit(slot):
                        slot.stop()
                        time.sleep(60)
                        continue
                except Exception as exc:
                    failures+=1
                    with self.lock:self.event(gpu,'service_failure',error=repr(exc),count=failures)
                    slot.stop()
                    if failures>=6:break
                    time.sleep(30*failures)
                    continue
                with self.lock:
                    if not self.todo:break
                    row=self.todo.popleft()
                    uid=row['episode_uid']
                    d=self.root/'episodes'/Path(row['spec']).stem
                    n=self.prior_attempts.get(uid,0)+len(list(d.glob('attempt_*')))+1
                    dst=d/f'attempt_{n:02d}'
                    dst.mkdir(parents=True)
                    self.event(gpu,'running',uid=uid,attempt=n,run=str(dst/'run'))
                try:
                    result=slot.attempt(row,dst)
                except Exception as exc:
                    failures+=1
                    (dst/'failure.log').write_text(traceback.format_exc())
                    # Never repeat an episode because its terminal result is unfavorable
                    # or an independent provenance check needs manual investigation.
                    again=n<3 and not terminal_evidence(dst/'run')
                    with self.lock:
                        if again:self.todo.append(row)
                        else:self.unresolved[uid]=str(dst)
                        self.event(gpu,'infrastructure_or_audit_error',uid=uid,error=repr(exc),retry=again)
                    row=None
                    slot.stop()
                    if failures>=4:break
                    time.sleep(15)
                    continue
                failures=0
                with self.lock:
                    self.results[uid]=result
                    with (self.root/'results.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
                    self.event(gpu,'verified',uid=uid,steps=result['steps'],success=result['success'])
                row=None
        finally:
            with self.lock:
                if row is not None:self.unresolved[row['episode_uid']]='supervisor_error'
                self.event(gpu,'releasing_services')
            slot.stop()
            with self.lock:self.event(gpu,'released')

    def after_ready(self,slot):
        return True

    def admit(self,slot):
        slot.ready()
        return self.after_ready(slot)

    def run(self):
        with ThreadPoolExecutor(max_workers=len(self.gpus)) as pool:
            fs=[pool.submit(self.work,gpu) for gpu in self.gpus]
            for f in fs:f.result()
        ok=len(self.results)==self.total and not self.unresolved and not self.todo
        self.event('batch','complete' if ok else 'incomplete')
        write(self.root/'final.json',dict(complete=ok,results=self.results,unresolved=self.unresolved,
             pending=[r['episode_uid'] for r in self.todo]))
        require(ok,'incomplete queue, inspect progress.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--gpus',nargs='+',type=int,required=True)
    parser.add_argument('--reconcile-latest',action='store_true',
                        help='Use the pinned history check and latest verified navigation surface from reset')
    a=parser.parse_args()
    if a.reconcile_latest:
        POLICY,COMMIT,HOOK=RECONCILE_POLICY,RECONCILE_COMMIT,LATEST
        require(sha(POLICY/'scripts/ch4_reconcile.py')==LATEST_SHA,'reconciliation source changed')
    root=a.root.resolve()
    require(sys.executable==PY and len(set(a.gpus))==len(a.gpus),'python or duplicate GPU')
    require(head(POLICY)==COMMIT and not sp.check_output(['git','-C',str(POLICY),'status','--porcelain']),'policy')
    sys.path.insert(0,str(HARNESS))
    import services
    require(sha(HARNESS/'services.py')=='de939c755299c1c33df08a838f4518c531aa6a40b131d6efd7af2661b4cd5dd2',
            'launcher changed')
    rows=inventory(root)
    require(not (root/'episodes').exists() and not (root/'progress.json').exists(),'new queue directory required')
    write(root/'queue.json',dict(rows=rows,env=ENV,commit=COMMIT,supervisor=head(Path(__file__).resolve().parent),
        gpus=a.gpus,started=time.time(),pid=os.getpid(),roster_sha=ROSTER,requested='active_only',
        hook=HOOK,policy_path=str(POLICY),hook_sha256=sha(POLICY/'scripts'/(HOOK.split(':')[0]+'.py'))))
    Batch(root,rows,a.gpus).run()
