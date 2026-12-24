"""Read-only reference, separate trial output, one active reset and no terminal retries."""
import argparse
import collections
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import time

from ch4_live92 import AV, PY, SPECS, head, read, require, sha, write

HERE=Path(__file__).resolve().parents[1]
BASE=AV/'runs'
PEER=BASE/'ch4_hm3dv1_lend3_20261224a'
PITCH=BASE/'ch4_pitch92_a8b3820_20261224a'
PROOFS=BASE/'ch4_regress207_20261224_6fff7ea/evidence.jsonl'
REFERENCE='b4f4afb4512a8ca2fa98bb02d17114a7d75c9515dd91692dc39f39949b2a90cf'
HOOK='ch4_review_guard:install'


def roster():
    require(sha(PROOFS)==REFERENCE,'cohort changed')
    rows=[json.loads(l)['record'] for l in PROOFS.read_bytes().splitlines()]
    todo=[]
    for w in rows:
        if not w['orig'] or w['success']:continue
        if w['uid'] in ('XB4GS9ShBRE:2','mL8ThkuaVTM:2'):group='C'
        elif w['count']>=100 and w['category']=='bed' and w['new_n']==500:group='B'
        else:continue
        idx='%04d'%w['index']
        spec=SPECS/(idx+'.json')
        d=read(spec)
        require(d['scene']+':'+str(d['row_index'])==w['uid'] and d['category']==w['category']
                and d['initial_fork'] is None and d['step_budget']==500 and d['seed']==100,'spec')
        prev=Path(w['active_path'])
        require(read(prev/'identity.json')['episode_sha256']==d['canonical_episode_sha256']
                and read(prev/'executed.json')['metrics']['success']==0,'baseline')
        todo.append(dict(group=group,idx=idx,uid=w['uid'],category=w['category'],spec=str(spec),
                         spec_sha256=sha(spec),episode_sha256=d['canonical_episode_sha256'],
                         shard_sha256=d['shard_sha256'],baseline=str(prev),old_actions=w['count'],
                         old_steps=w['new_n']))
    require(len(todo)==8 and len({r['idx'] for r in todo})==8,'unexpected cohort')
    return sorted(todo,key=lambda r:(r['old_steps'],r['group']!='C',r['idx']))


def choose():
    """Do not interpret other workers unloading between episodes as free capacity."""
    ram=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
             if x.startswith('MemAvailable:'))/2**20
    data=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                          '--format=csv,noheader,nounits'],text=True,timeout=20)
    pitch,peer=read(PITCH/'progress.json'),read(PEER/'progress.json')
    now=time.time()
    eligible=[]
    for row in data.splitlines():
        g,free,busy=map(int,row.split(','))
        if g not in (0,1,3):continue
        jobs=[w['t'] for w in peer['workers'].values() if w.get('physical_gpu')==g and w['stage']=='running']
        reviews=[w['started'] for w in pitch['workers'].values() if w['gpu']==g]
        if not jobs and not peer.get('complete'):continue
        if not reviews and not pitch.get('complete'):continue
        if any(now-t<100 for t in jobs+reviews):continue
        if (free>={3:20480,0:24576,1:22528}[g] and ram>86 and os.getloadavg()[0]<104
                and shutil.disk_usage(BASE).free>190*2**30 and shutil.disk_usage('/dev/shm').free>48*2**30):
            eligible.append((free,g,busy))
    return max(eligible,default=(0,None,100)),data.strip()


def wait_for_slot():
    stable=[]
    last=0
    while True:
        try:
            (free,g,busy),sample=choose()
            if g is None or (stable and stable[-1][0]!=g):stable=[]
            if g is not None:stable.append((g,busy))
            if len(stable)>=3 and sum(v for _,v in stable[-3:])<270:
                print('admitted',g,free,stable[-3:],flush=True)
                return g
            if time.time()-last>180:
                print('resource_wait',time.ctime(),sample.replace('\n',' | '),flush=True)
                last=time.time()
        except (OSError,ValueError,sp.SubprocessError) as exc:
            print('sampling',repr(exc),flush=True)
            stable=[]
        time.sleep(12)


def verify(root,r,commit):
    run=root/'run'
    d=read(run/'executed.json')
    rc=read(run/'single_env.json')
    require(rc['hook']==HOOK and rc['hook_sha256']==sha(HERE/'scripts/ch4_review_guard.py')
            and rc['spec_sha256']==r['spec_sha256'] and rc['sha256_episode']==r['episode_sha256']
            and d['uid']==r['uid'] and read(root/'trial.json')['commit']==commit,'receipt mismatch')
    ref=read(Path(r['baseline'])/'identity.json')
    new=read(run/'identity.json')
    require(all(ref[k]==new[k] for k in ('scene','row_index','start_position','start_rotation',
            'shard_sha256','episode_sha256')), 'different reset')
    ev=[json.loads(x) for x in (run/'active/events.jsonl').read_bytes().splitlines()]
    n=collections.Counter(e['event'] for e in ev)
    require(n['review_yolo']==n['obs']==d['steps'],'incomplete hook trace')
    met=d['metrics']
    return dict(uid=r['uid'],group=r['group'],success=int(met['success']),spl=met['metrics']['spl'],
                reason=met['failure_reason'],steps=d['steps'],old_steps=r['old_steps'],
                overrides=n['override'],old_overrides=r['old_actions'],triggers=n['trigger'],
                rounds=n['round'],guard=n['native_guard'],rejects=n['object_rejected'],
                detector_miss=sum(e['event']=='review_exit_check' and e['result']=='observed_no_target' for e in ev),
                skipped=sum(c.get('reason') in ('object_review_rejected','object_round_limit')
                            for e in ev if e['event']=='signal' for c in e['info']['candidates']),
                reviews=n['semantic_request'],path=str(run),action_sha256=d['executed_sha256'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--commit',required=True)
    a=parser.parse_args()
    dest=a.root.resolve()
    require(dest.parent==BASE and dest.name.startswith('ch4_guard8_'),'unsafe output')
    rows=roster()
    dest.mkdir(exist_ok=True)
    with (dest/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=dict(commit=a.commit,hook=HOOK,roster=rows,reference=REFERENCE)
        if not (dest/'plan.json').exists():write(dest/'plan.json',plan)
        require(read(dest/'plan.json')==plan,'changed plan')
        for r in rows:
            path=dest/'episodes'/r['idx']
            path.mkdir(parents=True,exist_ok=True)
            if (path/'result.json').exists():continue
            print('pending',r['uid'],time.ctime(),flush=True)
            for previous in sorted(path.glob('attempt_*')):
                if (previous/'run/executed.json').exists():
                    write(path/'result.json',verify(previous,r,a.commit))
                    break
                require((previous/'exit.json').exists(),'unresolved earlier attempt')
            while not (path/'result.json').exists():
                g=wait_for_slot()
                require(head(HERE)==a.commit and not sp.check_output(['git','status','--porcelain','-uno'],cwd=HERE),
                        'fixed checkout changed')
                attempts=list(path.glob('attempt_*'))
                require(len(attempts)<5,'check repeated resource failures')
                out=path/('attempt_%02d'%(len(attempts)+1))
                cmd=[PY,'-Bu','scripts/ch4_occlusion_trial.py',str(out),'--spec',r['spec'],
                     '--gpu',str(g),'--guarded-key-view']
                with (path/(out.name+'.log')).open('xb') as log:
                    proc=sp.Popen(cmd,cwd=HERE,stdout=log,stderr=sp.STDOUT)
                    print('running',r['uid'],g,proc.pid,time.ctime(),flush=True)
                    code=proc.wait()
                if code and not (out/'run/executed.json').exists():
                    msg=read(out/'exit.json').get('error','')
                    print('attempt_failed',msg,flush=True)
                    if 'insufficient headroom' in msg or 'service startup' in msg:
                        time.sleep(120)
                        continue
                    raise RuntimeError('check '+str(out))
                write(path/'result.json',verify(out,r,a.commit))
            print('verified',read(path/'result.json'),flush=True)
            results=[read(q) for q in sorted(dest.glob('episodes/*/result.json'))]
            with (dest/('verified_%02d.csv'%len(results))).open('x',newline='') as fp:
                writer=csv.DictWriter(fp,fieldnames=list(results[0]))
                writer.writeheader()
                writer.writerows(results)
        print('complete',time.ctime())


if __name__=='__main__':main()
