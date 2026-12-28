"""Independent reset pairs for the frozen birth-scan cohort. Never dispatch a completed terminal again."""
from collections import Counter
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
import traceback

HERE = Path(__file__).resolve().parents[1]
R = Path('/home/zyq/AV-Nav/runs')
MAIN = R/'ch4_hm3dv1_name_20261228a'
AUDIT = R/'ch4_flip979_20261228a/audit.csv'
DIGEST = 'a38c9b8a3bf26d4e9f122ff58e5627a5cb8a9ffd1dfe00340c90e82a76bc358c'
SUP = R/'worktrees/ch4-name-main-551ce6f'
BASE = '2b2a8c5eed4e2029e02d0fe3fa6ba016f5f84a1f'
HOOKS = dict(A='ch4_name_live:install', B='ch4_init_delay:install')
sys.path.insert(0, str(SUP/'scripts'))
import ch4_live92 as live
import ch4_live92_metrics as audits
from ch4_live92 import read, write, require, sha, head
sys.path.insert(0, str(HERE/'scripts'))
LIMITS = dict(cold=28672, warm=21504, load=90, memory=105, disk=235, shm=48,
              main_age=95, mean_util=87, gpu_order=[3,0])
PORTS = range(13000,13798,3)


def lines(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def save(p, obj):
    tmp = p.with_suffix('.new')
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False))
    tmp.replace(p)


def roster():
    require(sha(AUDIT)==DIGEST, 'changed cohort')
    ref = read(MAIN/'comparison_reference.json')
    with AUDIT.open(encoding='utf-8-sig') as f:
        rows = [x for x in csv.DictReader(f) if x['group']=='remaining' and x['pair'] in ('10','01')
                and x['original_mode']=='initialize' and x['override_at_fork']=='True']
    require(Counter(x['pair'] for x in rows)=={'10':27,'01':3} and
            len(set(x['uid'] for x in rows))==30, 'cohort split')
    for x in rows:
        u = x['uid']
        r = ref[u]
        spec = live.check_spec(r)
        old = Path(x['run'])
        ident = read(old/'identity.json')
        require(r['dataset_row_sha256']==x['row_sha256'] and str(r['baseline_success'])==x['baseline']
                and ident['episode_sha256']==r['canonical_sha256']
                and read(old/'executed.json')['executed_sha256']==x['action_sha256']
                and read(spec)['initial_fork'] is None, 'archive '+u)
    # Order is fixed before running. Interleave the three recovered controls early.
    order = sorted(rows,key=lambda x:(int(x['steps'])+int(x['baseline_steps']),x['uid']))
    chosen = [x for x in order if x['pair']=='10']
    for i,x in enumerate(v for v in order if v['pair']=='01'):
        chosen.insert(1+2*i,x)
    return [dict(ref[x['uid']],history=x['pair'],version=x['version'],old_run=x['run'],
                 fork=int(x['first_diff']),order='BA' if i%2==0 else 'AB')
            for i,x in enumerate(chosen)]


def setup(commit):
    q=read(MAIN/'queue.json')
    require(head(HERE)==commit and head(SUP)==q['supervisor']=='551ce6feece729d288905a75a955291ba0d1902b'
            and q['commit']==BASE and q['env']==live.ENV and q['python']==sys.executable==live.PY
            and q['step_budget']==500 and q['seed']==100 and q['voxel_m']==.15
            and q['side_unknown_fraction']==.005 and q['model']==read(live.QREF)['model'],
            'runtime drift')
    require(Path(live.__file__).parent==SUP/'scripts' and Path(audits.__file__).parent==SUP/'scripts',
            'wrong audit module')
    require(not sp.check_output(['git','status','--porcelain'],cwd=HERE),'dirty experiment')
    require(sha(live.HARNESS/'services.py')==q['launcher_sha'] and
            all(sha(HERE/'scripts'/k)==v for k,v in q['policy_sources'].items()),'policy drift')
    import ch4_name_payload as validate
    require(Path(validate.name.__file__).parent==HERE/'scripts','review verifier')
    sys.path.insert(0,str(live.HARNESS))
    import services
    live.services=services
    live.POLICY,live.COMMIT=HERE,commit
    live.collect=collect
    return dict(commit=commit, policy_parent=BASE, supervisor=q['supervisor'], python=sys.executable,
                seed=100, budget=500, hooks=HOOKS, sources=dict(q['policy_sources'],
                **{'ch4_init_delay.py':sha(HERE/'scripts/ch4_init_delay.py')}),
                ordering='alternating BA/AB with original recoveries in slots 2,4,6',
                model=q['model'],dataset=q['dataset'],voxel=.15,side_unknown_fraction=.005,
                env=live.ENV,limits=LIMITS,port_range=[PORTS.start,PORTS.stop],source=sha(AUDIT),
                rows=roster())


def collect(run,row,commit,chat,first,*,expected_hook):
    require(expected_hook in HOOKS.values(),'unknown arm')
    # Both hooks use precisely the same goal-disclosed naming request and verdict validator.
    # This supervisor is strictly serial. Pin the checker to the actual hook of this invocation.
    audits.NAME=expected_hook
    audits.NAME_SHA=sha(HERE/'scripts'/(expected_hook.split(':')[0]+'.py'))
    x=audits.collect(run,row,commit,chat,first,expected_hook=expected_hook)
    cfg=read(run/'birth.json')
    require(all(cfg['sources'].get(k)==v for k,v in read(MAIN/'queue.json')['policy_sources'].items()
                if k.endswith('.py')),'online dependencies')
    orig=read(Path(row['old_run'])/'identity.json')
    ident=read(run/'identity.json')
    require(all(ident[k]==orig[k] for k in ('scene','row_index','start_position','start_rotation',
                                           'episode_sha256','shard_sha256')),'reset mismatch')
    ev=lines(run/'active/events.jsonl')
    get=lambda k:[v for v in ev if v['event']==k]
    steps=lambda k:[v['t'] for v in get(k)]
    require(steps('review_yolo')==list(range(x['steps'])),'missing observation')
    held=steps('init_delay_hold')
    released=steps('init_delay_release')
    if expected_hook==HOOKS['B']:
        require(held and held==list(range(len(held))) and
                (released==[len(held)] or not released and len(held)==x['steps']),
                'missing initialization boundary')
        require(not set(held).intersection(steps('override')+steps('trigger')+steps('semantic_request')),
                'premature takeover')
    else:
        require(not held and not released,'control contaminated')
    return dict(x,history=row['history'],arm='B' if expected_hook==HOOKS['B'] else 'A',
                held=len(held),released=released,retained=sum(e['retained'] for e in get('init_delay_hold')),
                first_override=next(iter(steps('override')),None),overrides=len(get('override')),
                trigger_steps=steps('trigger'),review_steps=steps('semantic_request'))


def compare(a,b):
    require(a['uid']==b['uid'] and a['arm']=='A' and b['arm']=='B','pair')
    dirs=[Path(x['path']) for x in (a,b)]
    aa,bb=[lines(d/'prefix.jsonl') for d in dirs]
    t=next((i for i,(x,y) in enumerate(zip(aa,bb)) if x['action']!=y['action']),None)
    n=min(len(aa),len(bb)) if t is None else t+1
    same=all(aa[i]['pre']==bb[i]['pre'] for i in range(n))
    ov={e['t'] for e in lines(dirs[0]/'active/events.jsonl') if e['event']=='override'}
    held=set(range(b['held']))
    return dict(uid=a['uid'],group=a['history'],category=a['category'],
                A=a['success'],B=b['success'],delta=b['success']-a['success'],
                step_A=a['steps'],step_B=b['steps'],spl_A=a['spl'],spl_B=b['spl'],
                terminal_A=a['stop_source'],terminal_B=b['stop_source'],
                reason_A=a['reason'],reason_B=b['reason'],same_gpu=a['gpu']==b['gpu'],
                reviews_A=a['reviews'],reviews_B=b['reviews'],triggers_A=a['triggers'],
                triggers_B=b['triggers'],held=b['held'],saved=b['retained'],
                A_early=len(ov & held),first_fork=t,same_obs=same,
                transfer_at_fork=t in ov and t in held and same,
                path_A=a['path'],path_B=b['path'])


def summary(pairs):
    counts=Counter((x['A'],x['B'])for x in pairs)
    out=dict(n=len(pairs),both_success=counts[1,1],both_failure=counts[0,0],
             rescued=counts[0,1],lost=counts[1,0],net=counts[0,1]-counts[1,0],
             early_action_pairs=sum(x['A_early']>0 for x in pairs),
             aligned_forks=sum(x['transfer_at_fork'] for x in pairs))
    if pairs:
        for k in ('A','B','spl_A','spl_B','step_A','step_B'):
            out[k]=sum(x[k] for x in pairs)/len(pairs)
    return out


class Private(live.Slot):
    def vision_base(self):
        return live.pair_port(PORTS)


def census(warm):
    free=lambda p:shutil.disk_usage(p).free/2**30
    memory=next(int(s.split()[1])for s in Path('/proc/meminfo').read_text().splitlines()
                if s.startswith('MemAvailable:'))/2**20
    if (memory<LIMITS['memory'] or free(R)<LIMITS['disk'] or free('/dev/shm')<LIMITS['shm']
            or os.getloadavg()[0]>LIMITS['load'] or not live.services.ready(14181,'gdino')):
        return {}
    main=read(MAIN/'progress.json')
    data=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                          '--format=csv,noheader,nounits'],text=True,timeout=20)
    allowed={}
    for s in data.splitlines():
        g,m,u=map(int,s.split(','))
        if g not in LIMITS['gpu_order'] or m<LIMITS['warm' if warm else 'cold']:continue
        lanes=[v for k,v in main['workers'].items() if k!='batch' and
               v.get('physical_gpu',v.get('gpu'))==g]
        if not main.get('complete') and main['stage']!='complete':
            if len(lanes)!=1 or lanes[0]['stage']!='running' or time.time()-lanes[0]['t']<LIMITS['main_age']:
                continue
        allowed[g]=(m,u)
    return allowed


class Runner:
    def __init__(self, root, cfg):
        self.root,self.cfg=root,cfg
        self.slot=None
        self.active={}
        self.writes=0
        self.done={}
        self.pairs={}
        self.blocked={}

    def status(self, stage, **info):
        rows=list(self.pairs.values())
        state=dict(stage=stage,time=time.time(),pid=os.getpid(),current=self.active,
                   verified=len(self.done),completed_pairs=len(rows),blocked=self.blocked,
                   overall=summary(rows),loss27=summary([x for x in rows if x['group']=='10']),
                   gain3=summary([x for x in rows if x['group']=='01']),
                   gpu=self.slot.gpu if self.slot else None,**info)
        save(self.root/'progress.json',state)
        print(time.ctime(),stage,len(self.done),len(rows),self.active,info,flush=True)

    def release(self):
        if self.slot:
            self.slot.stop()
            self.slot=None

    def admit(self, preferred):
        windows={g:[] for g in LIMITS['gpu_order']}
        last=0
        while True:
            if self.slot and (time.time()-self.slot.start>live.LEASE-4*3600 or
                             any(p.poll() is not None for p in self.slot.procs.values())):
                self.release()
            try:
                snapshot=census(bool(self.slot))
            except (OSError,ValueError,sp.SubprocessError) as exc:
                print('resource sample',repr(exc),flush=True)
                snapshot={}
            for g,v in windows.items():
                if g not in snapshot or (self.slot and self.slot.gpu!=g):
                    v.clear()
                else:
                    v.append(snapshot[g][1])
                    del v[:-5]
            if self.slot and self.slot.gpu not in snapshot:
                self.release()
                windows={g:[] for g in LIMITS['gpu_order']}
                time.sleep(20)
                continue
            eligible=[g for g,v in windows.items() if len(v)==5 and
                      sum(v)/len(v)<LIMITS['mean_util'] and (preferred is None or preferred==g)]
            if eligible:
                g=eligible[0]
                if self.slot:
                    self.status('admitted',sample=snapshot)
                    return
                self.slot=Private(self.root,g)
                self.slot.env['CH4_OA_GPU']=str(g)
                self.status('private_services',sample=snapshot)
                try:
                    self.slot.ready()
                except (ValueError,TimeoutError,OSError) as exc:
                    self.status('service_retry',error=repr(exc))
                    self.release()
                    time.sleep(80)
                windows={g:[] for g in LIMITS['gpu_order']}
                continue
            if time.time()-last>180:
                self.status('waiting_resources',sample=snapshot,preferred=preferred)
                last=time.time()
            time.sleep(5)

    def submit(self,row,arm,preferred):
        uid=row['episode_uid']
        folder=self.root/'episodes'/('%04d'%int(row['global_index']))/arm
        folder.mkdir(parents=True,exist_ok=True)
        attempts=sorted(folder.glob('attempt_*'))
        for prev in attempts:
            if (prev/'verified.json').exists():
                return read(prev/'verified.json')
            if live.terminal_evidence(prev/'run'):
                # Do not repeat a terminal, including one that failed a receipt check.
                raise RuntimeError('unverified terminal: '+str(prev))
            require((prev/'exit.json').exists(),'inspect incomplete attempt '+str(prev))
        for counter in range(len(attempts)+1,5):
            self.active=dict(uid=uid,arm=arm,history=row['history'],attempt=counter)
            self.admit(preferred)
            path=folder/('attempt_%02d'%counter)
            path.mkdir()
            live.HOOK=HOOKS[arm]
            self.active['run']=str(path/'run')
            self.status('running',hook=live.HOOK)
            try:
                rec=self.slot.attempt(row,path)
                return rec
            except Exception:
                (path/'exception.log').write_text(traceback.format_exc())
                if live.terminal_evidence(path/'run') or not (path/'exit.json').exists():
                    raise
                self.status('nonterminal_error',attempt_path=str(path))
                self.release()
                time.sleep(90)
        raise RuntimeError('repeated nonterminal attempts '+uid)

    def execute(self):
        try:
            for row in self.cfg['rows']:
                uid=row['episode_uid']
                preferred=None
                for arm in row['order']:
                    try:
                        result=self.submit(row,arm,preferred)
                        require(result['uid']==uid and result['arm']==arm,'inconsistent ledger')
                        self.done[(uid,arm)]=result
                        preferred=result['gpu']
                        self.status('verified')
                    except Exception as exc:
                        traceback.print_exc()
                        self.blocked[uid+arm]=repr(exc)
                        self.status('check_required')
                        self.release()
                        if not self.done or len(self.blocked)>=3:raise
                        break
                if all((uid,a) in self.done for a in HOOKS):
                    pair=compare(self.done[uid,'A'],self.done[uid,'B'])
                    self.pairs[uid]=pair
                    save(self.root/'pairs.json',self.pairs)
                    buf=self.root/'pairs.tmp'
                    with buf.open('w',encoding='utf-8-sig',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=list(pair))
                        w.writeheader()
                        w.writerows(self.pairs.values())
                    buf.replace(self.root/'pairs.csv')
                    self.status('paired')
        finally:
            self.release()
        self.active={}
        self.status('complete' if len(self.pairs)==30 else 'needs_audit')


def main():
    commit=sys.argv[1]
    cfg=setup(commit)
    if sys.argv[2]=='--check':
        print('preflight',len(cfg['rows']),[(x['episode_uid'],x['order'])for x in cfg['rows'][:6]],census(False))
        return
    root=Path(sys.argv[2]).resolve()
    require(root.parent==R and root.name.startswith('ch4_init30_'),'unsafe path')
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/'plan.json').exists():
            write(root/'plan.json',cfg)
        require(read(root/'plan.json')==cfg,'resume config changed')
        write(root/('start_%d.json'%time.time_ns()),dict(time=time.time(),argv=sys.argv,pid=os.getpid(),
            hardware=sp.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True)))
        runner=Runner(root,cfg)
        try:
            runner.execute()
        except BaseException:
            runner.status('interrupted',error=traceback.format_exc()[-800:])
            raise


if __name__=='__main__':
    main()
