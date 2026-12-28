"""Transfer each live HM3Dv1 lane only after its own original episode has exited."""
from collections import Counter
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
import traceback

import ch4_name39 as name
from ch4_name39 import guard, live, rem, head, sha, read, write, require, lines
from ch4_guard_remaining import d, process, metrics

SRC=name.MAIN
OUT=rem.RUNS/'ch4_hm3dv1_name_20261228a'
REV='c38382fc497ec916f2fbf9b30ee9604ecd1677e8'
PID,MON=2087570,2087569
TICKS=566053447
STAMPS=('progress.json','queue.json','results.jsonl','events.jsonl','carryover.json','comparison_reference.json')


def owner():
    a,z=process(PID),process(MON)
    require(a['ticks']==z['ticks']==TICKS and a['parent']==MON and z['parent']==1
            and a['state']==z['state']=='T' and d.children(MON)=={PID}
            and d.command(MON)[:3]==[b'tmux',b'-L',b'ch4guardmain25a']
            and d.command(PID)==[os.fsencode(x) for x in [live.PY,'-Bu','scripts/ch4_guard_remaining.py',SRC]]
            and head((Path('/proc')/str(PID)/'cwd').resolve())==REV,'wrong frozen dispatcher')


def terminal(run,row):
    launch=read(run.parent/'launch.json')
    require(launch['uid']==row['episode_uid'] and launch['commit']==guard.GUARD,'wrong source')
    rec=guard.guard_collect(run,row,guard.GUARD,Path(launch['chat']),launch['first_call'],
                            expected_hook=metrics.GUARD)
    return dict(rec,path=str(run),gpu=launch['gpu'],global_index=int(row['global_index']),
                category=row['target_category'],source_tag=row['failure_reason'],
                baseline_policy_diff=int(row['policy_diff']))


def partition(q,s,prior,verified,events,recovered,ref):
    require(len(prior)+len(q['rows'])==len(ref)==2000 and
            all(ref[r['episode_uid']]==r for r in q['rows']) and
            s['overall']==rem.compare(prior+verified,ref),'source mismatch')
    ids={r['uid'] for r in recovered}
    require(len(ids)==len(recovered) and ids==set(s['unresolved']),'audit mismatch')
    # Repair the projection in memory only, and only for independently verified terminals.
    adjusted=[dict(e,stage='verified') if e.get('uid') in ids and
              e['stage']=='infrastructure_or_audit_error' and not e['retry'] else e for e in events]
    kept=prior+verified+recovered
    pending,active,carry=guard.partition(q['rows'],prior,verified+recovered,adjusted,q['prior_attempts'])
    require(s['pending']==len(pending) and set(active)==set(guard.LANES)
            and Counter(pending+list(active.values())+[r['uid'] for r in kept])==Counter(ref.keys()),
            'overlap or gap in assigned IDs')
    return kept,pending,active,carry


def snapshot():
    owner()
    q,s=read(SRC/'queue.json'),read(SRC/'progress.json')
    ref=read(SRC/'comparison_reference.json')
    require(q['pid']==PID and q['supervisor']==REV and q['commit']==guard.GUARD
            and q['hook']==metrics.GUARD and q['env']==live.ENV and q['limits']==rem.LIMITS
            and q['voxel_m']==.15 and q['side_unknown_fraction']==.005 and q['per_band_max_unknown']==76,
            'wrong reference')
    prior=read(SRC/'carryover.json')
    records=lines(SRC/'results.jsonl')
    events=lines(SRC/'events.jsonl')
    recovered=[]
    for uid,path in s['unresolved'].items():
        run=Path(path)/'run'
        require(run.parents[3]==SRC and read(run.parent/'exit.json')['code']==0,'wrong archive')
        recovered.append(terminal(run,ref[uid]))
    kept,pending,active,carry=partition(q,s,prior,records,events,recovered,ref)
    for uid in pending:
        row=ref[uid]
        live.check_spec(row)
        parent=SRC/'episodes'/Path(row['spec']).stem
        require(all(not live.terminal_evidence(p/'run') and not (p/'verified.json').exists()
                    for p in parent.glob('attempt_*')),'completed retry '+uid)
    held={}
    children=set()
    for k,uid in active.items():
        e=s['workers'][str(k)]
        run=Path(e['run'])
        launch=read(run.parent/'launch.json')
        wrapper=read(run.parent/'pid.json')['pid']
        svc=Path(launch['chat']).parent
        require(launch['uid']==uid==e['uid'] and e['stage']=='running'
                and launch['commit']==guard.GUARD and run.parents[3]==SRC and
                launch['gpu']==e['physical_gpu']==guard.LANES[k]
                and svc==Path(launch['vision']).parent and svc.parent==SRC/'services',
                'wrong lane')
        procs=dict(episode=wrapper,**read(svc/'pids.json'))
        stamps={}
        for label,pid in procs.items():
            state=process(pid)
            require(state['parent']==PID and pid not in children,'foreign child')
            if state['state']!='Z':
                cmd=d.command(pid)
                if label=='episode':
                    require(cmd==[os.fsencode(x) for x in launch['cmd']],'wrong episode')
                else:
                    require(os.fsencode(launch['chat' if label=='qwen' else 'vision']) in cmd,'wrong service')
            children.add(pid)
            stamps[label]=dict(pid=pid,ticks=state['ticks'])
        held[k]=dict(event=e,procs=stamps,launch=launch)
    require(d.children(PID)==children and len(children)==15,'child set changed')
    meta=dict(pid=PID,monitor=MON,ticks=TICKS,held=held,source=str(SRC),at=time.time(),
              receipts={k:sha(SRC/k) for k in STAMPS},prior_count=len(kept),attempts=carry,
              original_pending=pending,restored=[r['uid'] for r in recovered])
    return meta,kept,ref,recovered


def setup():
    require(Path.cwd()==guard.HERE and sys.executable==live.PY,'wrong runtime')
    for tree in (guard.HERE,name.POLICY):
        require(not sp.check_output(['git','-C',str(tree),'status','--porcelain']),'dirty tree')
    require(head(name.POLICY)==name.COMMIT and all(sha(name.POLICY/'scripts'/k)==v for k,v in name.HASHES.items())
            and sha(live.HARNESS/'services.py')==guard.HARNESS_SHA,'unverified policy')
    require(sha(rem.REG)==rem.FILES[rem.REG] and sha(rem.MASTER)==rem.FILES[rem.MASTER],'dataset registry')
    sys.path.insert(0,str(live.HARNESS))
    import services
    live.services=services
    live.POLICY,live.COMMIT,live.HOOK,live.collect=name.POLICY,name.COMMIT,metrics.NAME,name.collect_naming
    sys.path.insert(0,str(name.POLICY/'scripts'))
    import ch4_name_payload as payload
    require(Path(payload.name.__file__).resolve().parent==name.POLICY/'scripts','wrong verifier')


def zombie(p):
    s=process(p['pid'])
    require(s['parent']==PID and s['ticks']==p['ticks'],'child identity changed')
    return s['state']=='Z'


def retire(meta):
    owner()
    children=[p for h in meta['held'].values() for p in h['procs'].values()]
    require(all(zombie(p) for p in children) and d.children(PID)=={p['pid'] for p in children},
            'still running')
    require(all(sha(SRC/k)==v for k,v in meta['receipts'].items()),'archive changed')
    # Retire the dedicated dispatcher alone. Its children have already exited.
    os.kill(PID,signal.SIGTERM)
    os.kill(PID,signal.SIGCONT)
    for _ in range(200):
        if process(PID)['state']=='Z':
            s=process(MON)
            require(s['state']=='T' and s['ticks']==TICKS,'wrong monitor')
            os.kill(MON,signal.SIGCONT)
            write(OUT/'retired.json',dict(pid=PID,time=time.time()))
            return
        time.sleep(.1)
    raise TimeoutError('old dispatcher')

class Batch(guard.GuardBatch):
    def __init__(self,meta,prior,lookup):
        self.meta=meta
        self.left=dict(meta['held'])
        self.failed_retained={}
        self.admitted=[lookup[u] for u in meta['original_pending']]
        degraded={e['physical_gpu'] for e in lines(SRC/'events.jsonl') if e['stage']=='infrastructure_or_audit_error'}
        super().__init__(OUT,self.admitted,prior,lookup,dict(meta['attempts']),degraded)

    def extra_status(self,rows,stage):
        recalc=self.cached is None or stage=='verified'
        st=rem.Remaining.extra_status(self,rows,stage)
        if recalc:
            all_rows=self.prior+rows
            def key(x):
                return x.get('policy_commit') or guard.POLICY_COMMIT
            st.update(since_92=rem.compare(all_rows[92:],self.lookup),
                      by_policy={k:rem.compare([r for r in all_rows if key(r)==k],self.lookup)
                                 for k in (guard.POLICY_COMMIT,guard.GUARD,name.COMMIT)},
                      policy_commit=name.COMMIT,hook=metrics.NAME)
        return dict(st,overall_total=len(self.lookup),stage='switching' if self.left else 'name_evaluation',
                    awaiting_old={str(k):v['event']['uid'] for k,v in self.left.items()},
                    retained_audit=self.failed_retained,complete=stage=='complete' and not self.failed_retained)

    def drain_one(self,lane):
        task=self.meta['held'][lane]
        event=task['event']
        child=task['procs']['episode']
        uid=event['uid']
        run=Path(event['run'])
        while not zombie(child):
            f=run/'prefix.jsonl'
            with self.lock:
                self.event(lane,'finishing_old',uid=uid,run=str(run),
                           steps=len(f.read_bytes().splitlines()) if f.exists() else 0)
            time.sleep(15)
        state=process(child['pid'])
        write(OUT/f'retained_exit_{lane}.json',dict(uid=uid,t=time.time(),status=state['status']))
        rec=None
        error=None
        retry=False
        if state['status']==0:
            try:
                rec=terminal(run,self.lookup[uid])
            except Exception:
                error=traceback.format_exc()
        elif not live.terminal_evidence(run) and event['attempt']<3:
            retry=True
        else:
            error='Nonzero exit with terminal evidence or exhausted retries'
        if rec is not None:
            write(OUT/f'retained_verified_{lane}.json',rec)
        with self.lock:
            if rec is not None:
                require(all(r['uid']!=uid for r in self.prior),'duplicate old terminal')
                self.prior.append(rec)
                self.previous=rem.metrics(self.prior)
                self.cached=None
            elif retry:
                self.prior_attempts[uid]=event['attempt']
                self.admitted.append(self.lookup[uid])
                self.todo.append(self.lookup[uid])
                self.total+=1
            else:
                self.failed_retained[uid]=str(run)
                (OUT/f'retained_error_{lane}.log').write_text(error)
            self.event(lane,'old_closed',uid=uid,verified=rec is not None,retry=retry,
                       success=None if rec is None else rec['success'])
        for k in ('vision','chat'):
            folder=Path(task['launch'][k])
            if not (folder/'released.json').exists():
                (folder/'release.request').touch(exist_ok=True)
        while not all(zombie(p) for p in task['procs'].values()):
            time.sleep(3)
        with self.lock:
            del self.left[lane]
            self.event(lane,'handoff',uid=uid)
            if not self.left:
                ids=[r['uid'] for r in self.prior]+[r['episode_uid'] for r in self.admitted]+list(self.failed_retained)
                require(Counter(ids)==Counter(self.lookup.keys()),'coverage')
                write(OUT/'carryover.json',self.prior)
                write(OUT/'boundary_closed.json',dict(prior=rem.metrics(self.prior),count=len(self.admitted),
                      retries=[r['episode_uid'] for r in self.admitted[len(self.meta['original_pending']):]],
                      pending_audit=self.failed_retained,t=time.time()))
                retire(self.meta)

    def work(self,lane):
        self.drain_one(lane)
        super().work(lane)


def main():
    import fcntl
    setup()
    require(not OUT.exists(),'new output required')
    with (SRC/'queue.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta,prior,ref,restored=snapshot()
        info=dict(snapshot=rem.metrics(prior),sup=head(guard.HERE),target=name.COMMIT,
                  held=[h['event']['uid'] for h in meta['held'].values()],pending=len(meta['original_pending']),
                  restored=[(r['uid'],r['success'],r['spl']) for r in restored])
        print(info,flush=True)
        if '--check' in sys.argv:return
        OUT.mkdir()
        write(OUT/'migration.json',meta)
        write(OUT/'comparison_reference.json',ref)
        write(OUT/'boundary_prior.json',prior)
        write(OUT/'restored.json',restored)
        write(OUT/'queue.json',dict(rows=[ref[u] for u in meta['original_pending']],previous=rem.metrics(prior),
              source=str(SRC),pid=os.getpid(),argv=sys.argv,supervisor=head(guard.HERE),commit=name.COMMIT,
              hook=live.HOOK,policy_path=str(live.POLICY),policy_sources=name.HASHES,
              hook_sha256=metrics.NAME_SHA,sector_sha256=name.HASHES['ch4_sector_live.py'],
              prior_attempts=meta['attempts'],env=live.ENV,env_per_lane=read(SRC/'queue.json')['env_per_lane'],
              physical_gpu=guard.LANES,gpus=list(guard.LANES),limits=rem.LIMITS,
              seed=100,step_budget=500,voxel_m=.15,side_unknown_fraction=.005,per_band_max_unknown=76,
              model=read(live.QREF)['model'],python=sys.executable,host=rem.machine(),started=time.time(),
              launcher_sha=guard.HARNESS_SHA,registry_sha=sha(rem.REG),master_sha=sha(rem.MASTER),
              dataset=read(rem.REG)['queue_sha'],boundary=sha(OUT/'migration.json')))
        batch=Batch(meta,prior,ref)
        batch.run()
        data=prior+list(batch.results.values())
        require(len(data)==len({x['uid'] for x in data})==2000,'incomplete sample')
        write(OUT/'overall_final.json',dict(**batch.cached,results=data))


if __name__=='__main__':
    main()
