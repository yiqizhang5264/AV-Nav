"""From-reset, single-lane AB/BA diagnostic. Only private endpoints are released."""
import json, os, sys, time, subprocess, traceback
from pathlib import Path
ROOT=Path('/home/zyq/AV-Nav/runs')
HERE=Path(__file__).resolve().parents[1]
SUP=ROOT/'worktrees/ch4-name39-sup-cf5499c'
sys.path.insert(0,str(SUP/'scripts'))
import ch4_name39 as sup
from ch4_name39 import live, guard, rem, head, read, write, require, sha

class Lane(guard.GuardLane):
    def vision_base(self):
        return live.pair_port(range(11000,11798,3))

def collect(run,row,commit,chat,first,*,expected_hook):
    rec=guard.metrics.collect(run,row,commit,chat,first,expected_hook=expected_hook)
    check=read(run/'outcome.json')['metrics']['metrics']
    require(check['success']==rec['success'] and check['spl']==rec['spl'],'outcome mismatch')
    require((run/'sa/sources.json').is_file(),'trace not installed')
    require(all(sha(HERE/'scripts'/k)==v for k,v in sup.HASHES.items()),'policy edited')
    return dict(rec,policy_commit=commit,decision_calls=len(list((run/'sa').glob('*.npz'))))

def main(dst,gpu):
    require(Path.cwd()==HERE and sys.executable==live.PY and gpu in [0,2,3],'runtime')
    require(head(SUP)=='cf5499cd21e777d2f44c8667f82fadcc324c0335','supervisor commit')
    for tree in (SUP,HERE):
        require(not subprocess.check_output(['git','-C',str(tree),'status','--porcelain']),'dirty')
    require(all(sha(HERE/'scripts'/k)==v for k,v in sup.HASHES.items()),'policy mismatch')
    require(sha(live.HARNESS/'services.py')==guard.HARNESS_SHA,'harness')
    sys.path.insert(0,str(live.HARNESS))
    import services
    live.services=services
    live.POLICY,live.COMMIT,live.collect=HERE,head(HERE),collect
    rem.LIMITS.update(cold_mib=22528,warm_mib=14336)
    q=read(sup.OUT/'queue.json')
    require(q['env']==live.ENV and q['commit']==sup.COMMIT,'paired settings')
    final=read(sup.OUT/'final.json')
    regress=[r for r in read(sup.OUT/'paired_reference.json') if r['success'] and not final['results'][r['uid']]['success']]
    lookup={x['episode_uid']:x for x in q['rows']}
    rows=[lookup[x['uid']] for x in sorted(regress,key=lambda x:x['global_index'])]
    require(len(rows)==2,'cohort')
    for row in rows:
        live.check_spec(row)
    a,b=guard.metrics.GUARD,guard.metrics.NAME
    jobs=[(rows[0],a),(rows[0],b),(rows[1],b),(rows[1],a)]
    if '--check' in sys.argv:
        print('validated',[(r['episode_uid'],hook) for r,hook in jobs],services.free(gpu))
        return
    dst.mkdir()
    slot=Lane(dst,gpu)
    slot.env['CH4_FRONTIER_TRACE']='1'
    write(dst/'config.json',dict(policy=head(HERE),supervisor=head(SUP),seed=100,budget=500,
          source=str(sup.OUT),source_sha=sha(sup.OUT/'final.json'),gpu=gpu,
          gpu_info=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True),
          pid=os.getpid(),started=time.time(),env=live.ENV,extra_env=dict(CH4_FRONTIER_TRACE=1,CH4_OA_GPU=str(gpu)),
          args=sys.argv,rows=rows,jobs=[(r['episode_uid'],h) for r,h in jobs],limits=rem.LIMITS,
          dataset=sha(rem.MASTER),versions=sup.HASHES,python=sys.executable))
    def event(kind,**kw):
        obj=dict(time=time.time(),stage=kind,**kw)
        print(json.dumps(obj),flush=True)
        with (dst/'events.jsonl').open('a') as file:
            print(json.dumps(obj),file=file)
    def room():
        state=read(sup.MAIN/'progress.json')['workers'][str(gpu)]
        return state['stage'] in ('released','running') and rem.ready(services.free(gpu),bool(slot.procs),rem.machine()) and services.ready(14181,'gdino')
    def admit():
        while True:
            if slot.procs and time.time()-slot.start>=live.LEASE-5*3600:
                slot.stop()
            if not room():
                if slot.procs and services.free(gpu)<14336:slot.stop()
                event('waiting',free=services.free(gpu))
                time.sleep(60)
                continue
            if not slot.procs:
                event('admission',free=services.free(gpu))
                if not all((time.sleep(5) or room()) for _ in range(3)):continue
                event('service_start')
            slot.ready()
            if room():return
            slot.stop()
            time.sleep(60)
    verified=[]
    try:
        for i,(row,live.HOOK) in enumerate(jobs):
            uid=row['episode_uid']
            folder=dst/('%02d'%i)
            for n in range(1,3):
                admit()
                path=folder/('attempt_%02d'%n)
                path.mkdir(parents=True)
                event('running',uid=uid,arm=live.HOOK,run=str(path/'run'),free=services.free(gpu))
                try:
                    record=slot.attempt(row,path)
                except Exception:
                    (path/'error.log').write_text(traceback.format_exc())
                    event('error',uid=uid,detail=traceback.format_exc()[-600:])
                    if n==2 or live.terminal_evidence(path/'run'):raise
                    slot.stop()
                    time.sleep(45)
                    continue
                verified.append(record)
                event('verified',uid=uid,arm=live.HOOK,steps=record['steps'],success=record['success'])
                break
    finally:
        slot.stop()
        event('released')
    require(len(verified)==len(jobs),'incomplete')
    write(dst/'final.json',dict(complete=True,records=verified))
    event('complete')

if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
