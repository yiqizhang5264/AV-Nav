"""Submit two sealed natural frontier ablations behind the shared native-policy GPU lock."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ARMS=('frontier_shadow','frontier_align')


def read(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def write_once(path,data):
    if path.exists():
        if read(path)!=data:raise ValueError('Frozen state mismatch: '+str(path))
        return
    tmp=path.with_name(path.name+f'.{os.getpid()}_{time.time_ns()}.tmp')
    with tmp.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
    try:os.link(tmp,path)
    finally:tmp.unlink()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def revision(directory):
    return subprocess.check_output(['git','-C',str(directory),'rev-parse','HEAD'],text=True).strip()


def summarize(out,job):
    wave=out/f"fit_{job['offset']:02d}"; baseline=[];rows={}
    for arm in ARMS:
        records=list(wave.glob(f'*_{arm}/attempt_*/record.json'))
        valid=[(p,read(p)) for p in records if read(p).get('status')=='complete']
        if len(valid)!=1:raise RuntimeError(f'Expected one completed {arm} in {wave}')
        path,record=valid[0]; attempt=path.parent; uid=job['uid']
        if record['uid']!=uid or record['row_sha256']!=job['row_sha256'] or record['seed']!=100:
            raise ValueError('Completed record has unexpected identity or seed')
        events=[]
        for tr in attempt.glob('ch4_*.jsonl'):
            events.extend(r for r in read_rows(tr) if r.get('event')=='frontier')
        corrections=[x for x in events if x.get('proposed') is not None]; changed=[x for x in events if x['native']!=x['executed']];outcome=read(attempt/'outcome.json')
        if arm=='frontier_shadow' and changed:raise ValueError('Shadow changed a native action')
        if outcome['truncated_protocol'] or len(outcome['actions'])!=record['action_count']:raise ValueError('Invalid terminal result')
        rows[arm]=dict(record=str(path),record_sha256=digest(path),success=record['success'],spl=record['spl'],n_steps=record['action_count'],natural_failure_label=outcome['metrics'].get('label'),frontier_cycles=len(events),proposed=len(corrections),would_differ=sum(q['native']!=q['proposed'] for q in corrections),actually_changed=len(changed),first_changed=changed[0]['t'] if changed else None,path_length_m=record['path_length_m'],action_sha256=outcome['action_sha256'],runtime_s=record['runtime_s'])
    a,b=[rows[arm] for arm in ARMS]
    return dict(uid=job['uid'],scene=job['scene'],row_sha256=job['row_sha256'],arms=rows,delta_success=b['success']-a['success'],delta_spl=b['spl']-a['spl'],delta_actions=b['n_steps']-a['n_steps'],same_action_sequence=a['action_sha256']==b['action_sha256'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('lease_root',type=Path);ap.add_argument('cohorts',type=Path);ap.add_argument('worker_tree',type=Path);ap.add_argument('worker_commit');ap.add_argument('out',type=Path);args=ap.parse_args();root=args.lease_root.resolve();out=args.out.resolve();tree=args.worker_tree.resolve()
    if revision(tree)!=args.worker_commit:raise ValueError('Runner checkout revision mismatch')
    here=tree/'research/chapter4';sys.path.insert(0,str(here));from reference_checks import active_lease;from continue_fit import lease_running;from source_pair import PYTHON
    cohort=args.cohorts/'fit.jsonl';reg=read(args.cohorts/'register.json');frozen=read_rows(cohort);cohort_hash=digest(cohort)
    if cohort_hash!=reg['queues']['fit']['file_sha256']:raise ValueError('Fit registration changed')
    out.mkdir(parents=True,exist_ok=True);jobs=[]
    for offset,arms in [(4,ARMS),(8,ARMS[::-1])]:
        r=frozen[offset];jobs.append(dict(offset=offset,uid=r['uid'],scene=r['scene'],row_index=r['row_index'],row_sha256=r['row_sha256'],arms=list(arms)))
    if len({j['scene'] for j in jobs})!=2:raise ValueError('Two distinct fit scenes expected')
    with (out/'manager.lock').open('a') as mgr:
        fcntl.flock(mgr,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(natural_step_limit=500,worker_commit=args.worker_commit,launcher_commit=revision(Path(__file__).parent),fit_queue_sha256=cohort_hash,policy_gpu=3,renderer_gpu=2,policy_gpu_lock=str(root/'.ch4_policy_gpu3.lock'),scheduled_rows=jobs,lease_mode='Follow active existing renewable local Qwen, DINO, SAM and YOLO services; no service ownership',seed=100)
        write_once(out/'schedule.json',spec);results=[]
        for j in jobs:
            dst=out/f"fit_{j['offset']:02d}"
            while not (dst/'completed.json').is_file():
                q=active_lease(root,'qwen04','qwen');v=active_lease(root,'vision03','vision')
                if not q or not v:time.sleep(30);continue
                cmd=[PYTHON,'-u',str(here/'cohort_wave.py'),str(args.cohorts),'fit',str(dst),'--qwen',str(q),'--vision',str(v),'--offset',str(j['offset']),'--count','1','--gpu','3','--arms',*j['arms']]
                log=out/f"wave_{j['offset']:02d}_{time.time_ns()}.log";print('Submitted',j['uid'],q.name,v.name,log.name,flush=True)
                with log.open('xb') as stream:
                    proc=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,CH4_RENDER_PHYSICAL_GPU='2',CH4_PAIRED_TRACE='1'))
                if not proc.returncode:continue
                if not lease_running(q,'qwen') or not lease_running(v,'vision'):
                    print('Awaiting renewed service leases; original attempts retained',flush=True);time.sleep(30);continue
                msg=f'Wave exited {proc.returncode} with live leases: {log}'
                write_once(out/f"failure_{time.time_ns()}.json",{'message':msg,'job':j});raise RuntimeError(msg)
            result=summarize(out,j);write_once(out/f"paired_{j['offset']:02d}.json",result);results.append(result)
        write_once(out/'completed.json',dict(jobs=results,recovered=sum(r['delta_success']==1 for r in results),regressed=sum(r['delta_success']==-1 for r in results),zero_intervention_pairs=sum(r['arms']['frontier_align']['actually_changed']==0 for r in results)))


if __name__=='__main__':main()
