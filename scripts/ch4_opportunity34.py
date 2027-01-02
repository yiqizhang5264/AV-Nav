"""Frozen 34 paired Habitat controls. Independent of the main queue and natural-terminal only."""
import csv
import fcntl
import hashlib
import json
import os
from collections import Counter,deque
from pathlib import Path
import subprocess as sp
import sys
import time
import traceback

import ch4_relink_single as prior
import ch4_binding_probe as split
b=prior.b
read,check=b.read,b.require
VERSION={'861a8f8':('ch4_review_guard:install','ch4_opportunity_live:install_guard'),
         '2b2a8c5':('ch4_name_live:install','ch4_opportunity_live:install_name')}
SRC=b.R/'ch4_p0value_checked_20270102a'
FORK_SHA='b194fbc9293c31a38fc71a7bc8b5f2854bb98ae84932586484a5b9dd88c5717c'
SOURCES=('ch4_opportunity.py','ch4_opportunity_live.py','ch4_retry_turn.py','ch4_night_floor.py',
         'ch4_opportunity34.py','ch4_local_sector.py','ch4_view_route.py','ch4_sector_review.py',
         'ch4_assoc20.py','ch4_relink_single.py','ch4_binding_probe.py','ch4_single_env.py','ch4_birth.py')
RUNS=('ch4_init30_20261228a','ch4_assoc20_20261229a','ch4_negpairs_20261231a',
      'ch4_p1pairs_20261231a','ch4_joint28_20261231a','ch4_dock14_20270101a',
      'ch4_native14_20270101a','ch4_p0_idle2_20270101a')
DONE=('complete','check_required','needs_audit','interrupted','waiting_for_existing_C_only','missing_reference')


def cohort():
    table=b.HERE/'docs/ch4_p0value_check_20270102/forks.csv'
    check(b.sha(table)==FORK_SHA and read(SRC/'done.json')['count']==1778,'wrong archive')
    refs=read(b.MAIN/'comparison_reference.json')
    groups={'budget':[],'frame':[],'restored':[]}
    with table.open(encoding='utf-8-sig') as f:
        for z in csv.DictReader(f):
            if int(z['recorded_success']):
                if int(z['qualified']):tag='frame'
                elif not int(z['baseline_success']):tag='restored'
                else:continue
            elif int(z['baseline_success']) and z['recorded_stop']=='budget' and int(z['strict_empty']):
                tag='budget'
            else:continue
            uid=z['uid']
            rec=read(SRC/('%04d.json'%int(z['order'])))
            r=refs[uid]
            d=Path(rec['path'])
            original=read(d/'executed.json')
            env=read(d/'single_env.json')
            old=VERSION[z['version']][0]
            check(rec['uid']==uid and old==rec['hook']==env['hook'] and rec['version'][:7]==z['version']
                  and original['executed_sha256']==rec['action_sha']==hashlib.sha256(bytes(original['actions'])).hexdigest()
                  and int(z['recorded_success'])==rec['success']==int(original['metrics']['success'])
                  and int(z['baseline_success'])==int(r['baseline_success'])==int(rec['base'])
                  and rec['episode_sha']==read(d/'identity.json')['episode_sha256']==r['canonical_sha256']
                  and rec['shard_sha']==r['shard_sha256'] and read(b.live.check_spec(r))['initial_fork'] is None
                  and env['budget']==500 and env['seed']==100 and env['voxel_m']==.15
                  and read(d/'birth.json')['control']=='live_from_reset','source mismatch '+uid)
            groups[tag].append(dict(r,tier=tag,history=str(rec['base'])+str(rec['success']),
                old_run=str(d),old_actions=rec['action_sha'],main_success=rec['success'],
                old_steps=rec['steps'],old_spl=rec['spl'],old_hook=old,old_version=rec['version']))
    check([len(a) for a in groups.values()]==[15,7,12],'strata')
    for g in groups.values():
        g.sort(key=lambda x:(x['old_steps'],x['episode_uid']))
    rows=[]
    for i in range(15):
        for key in (('budget','frame','restored') if i%2==0 else ('budget','restored','frame')):
            if i<len(groups[key]):
                r=groups[key][i]
                # Balance the order in each stratum and keep both arms adjacent.
                rows.append(dict(r,order='BA' if (i+int(key=='frame'))%2==0 else 'AB'))
    check(len({r['episode_uid']for r in rows})==34 and
          Counter(r['old_version'][:7]for r in rows)=={'861a8f8':8,'2b2a8c5':26},'roster')
    return rows


def hooks(r):
    return dict(zip('AB',VERSION[r['old_version'][:7]]))


def collect(run,row,commit,chat,first,*,expected_hook):
    arm,=[a for a,h in hooks(row).items() if h==expected_hook]
    family='NAME' if row['old_hook']==VERSION['2b2a8c5'][0] else 'GUARD'
    saved={k:getattr(b.audits,k) for k in (family,family+'_SHA')}
    try:
        setattr(b.audits,family,expected_hook)
        setattr(b.audits,family+'_SHA',b.sha(b.HERE/'scripts'/(expected_hook.split(':')[0]+'.py')))
        rec=b.audits.collect(run,row,commit,chat,first,expected_hook=expected_hook)
    finally:
        for k,v in saved.items():setattr(b.audits,k,v)
    old=Path(row['old_run'])
    check(read(run/'identity.json')==read(old/'identity.json'),'reset mismatch')
    env,prev=[read(path/'single_env.json') for path in (run,old)]
    check(all(env[k]==prev[k] for k in ('seed','budget','voxel_m','spec_sha256','sha256_episode',
                'wrapper_sha256','harness')),'runtime drift')
    check(read(run/'launch.json')['runtime']==read(old/'launch.json')['runtime'],'archive runtime')
    deps=read(run/'birth.json')['sources']
    check(all(deps.get(k)==v for k,v in SOURCES_USED.items() if k.endswith('.py')),'sources')
    ev=b.lines(run/'active/events.jsonl')
    changed=[e for e in ev if e['event']=='value_decision']
    check(arm=='B' or not changed,'control contamination')
    check([v['t']for v in ev if v['event']=='review_yolo']==list(range(rec['steps'])),'missing yolo status')
    check(all(e['attempt'] in (2,3) and e['phase']=='trip' for e in changed),'outside repair')
    replace=[e['t']for e in changed if e['decision']=='replace']
    defer=[e['t']for e in changed if e['decision']=='defer']
    check(replace==[e['t']for e in ev if e['event']=='value_station'] and
          defer==[e['t']for e in ev if e['event']=='return_to_native' and e['reason']=='value_deferred'],
          'changed decision not reflected in controller')
    rec.update(arm=arm,hook=expected_hook,tier=row['tier'],n_scored=len(changed),
        replacements=replace,deferrals=defer,diagnostic_s=sum(e['elapsed'] for e in changed),
        active_steps=sum(e['event']=='override' and e['phase'] in ('plan','trip','repair') for e in ev),
        valid_images=sum(e['event']=='exposure' and bool(e['projected'] and e['check']['valid']) for e in ev),
        prefix_sha=b.sha(run/'prefix.jsonl'),event_sha=b.sha(run/'active/events.jsonl'))
    return rec


def setup(commit):
    global SOURCES_USED
    b.roster=cohort
    b.PORTS=range(40002,40998,3)
    b.LIMITS.update(gpu_order=[0,3,1,2],window=9,mean_util=45,main_age=120,
       cold=17920,warm=11520,vision_peak=6400,split_policy=12288,split_vision=12288,
       split_vision_dual=12800,memory=140,shm=60,load=75,secondary_age=180,max_warm_s=360,
       priority_01=dict(policy_floor=10752,vision_floor=11776,policy_launch=11520,policy_mean=11264,
                        vision_launch=12288,policy_mean_util=55,vision_mean_util=60,
                        private_vision_no_cache=True),
       idle2=dict(cold=15360,warm=8960,upper=15872,max_util=15,max_age=150),
       shared_01=dict(policy_floor=15360,vision_floor=19456,policy_budget=5120,
                      min_actions=10,main_recent=140,secondary_recent=120))
    cfg=b.setup(commit)
    b.live.collect=collect
    cfg['sources'].update({k:b.sha(b.HERE/'scripts'/k) for k in SOURCES})
    SOURCES_USED=cfg['sources']
    cfg.update(hooks={k:dict(zip('AB',v)) for k,v in VERSION.items()},
          source=FORK_SHA,source_root=str(SRC),batch='34 consecutive pairs, both arms independently reset',
          ordering='alternating order by stratum, interleaved cases, no terminal replays',
          devices='single low priority worker, private local CPU Qwen, private vision, main/other queues first')
    # Serialize tuple fields exactly as the immutable on-disk plan.
    return json.loads(json.dumps(cfg,allow_nan=False))


def compare(r,a,z):
    check(a['uid']==z['uid']==r['episode_uid'] and a['arm']=='A' and z['arm']=='B','bad pair')
    seq=[b.lines(Path(w)/'prefix.jsonl') for w in (a['path'],z['path'],r['old_run'])]
    def fork(i,j,k):
        return next((u for u,(left,right) in enumerate(zip(seq[i],seq[j])) if left[k]!=right[k]),None)
    check(seq[0][0]['pre']==seq[1][0]['pre'],'A/B birth image mismatch')
    t=min(z['replacements']+z['deferrals'],default=None)
    first=fork(0,1,'action')
    pre=fork(0,1,'pre')
    return dict(uid=a['uid'],tier=r['tier'],A=a['success'],B=z['success'],historical=r['main_success'],
         old_steps=r['old_steps'],old_spl=r['old_spl'],steps_A=a['steps'],steps_B=z['steps'],
         spl_A=a['spl'],spl_B=z['spl'],saved=a['steps']-z['steps'],delta_spl_pp=100*(z['spl']-a['spl']),
         active_saved=a['active_steps']-z['active_steps'],replacements=z['replacements'],deferrals=z['deferrals'],
         first_change=t,first_action=first,first_pre=pre,archive_fork=fork(0,2,'action'),
         archive_first_pre=fork(0,2,'pre'),same_gpu=a['gpu']==z['gpu'],
         aligned=bool(t is not None and first is not None and t<=first and (pre is None or pre>first)),
         stop_A=a['stop_source'],stop_B=z['stop_source'])


def stats(rows):
    n=len(rows)
    if not n:return {'n':0}
    def avg(k):return round(sum(r[k] for r in rows)/n,5)
    return dict(n=n,A=sum(r['A']for r in rows),B=sum(r['B']for r in rows),
        rescue=sum(r['B']>r['A']for r in rows),loss=sum(r['B']<r['A']for r in rows),
        archival_recovery=sum(r['B']>r['historical']for r in rows),
        archival_loss=sum(r['B']<r['historical']for r in rows),
        control_drift=sum(r['A']!=r['historical']for r in rows),
        actions_saved=avg('saved'),active_saved=avg('active_saved'),spl_pp=avg('delta_spl_pp'),
        intervened=sum(r['first_change'] is not None for r in rows),
        aligned_rescue=sum(r['aligned'] and r['B']>r['A'] for r in rows),
        aligned_loss=sum(r['aligned'] and r['B']<r['A'] for r in rows))


def fits_pair(p,v,free,lim):
    # A brief dip is tolerated only for this split. Require warm headroom
    # again at actual service and policy launch, after a full sample window.
    if (p,v)==(0,1):
        r=lim['priority_01']
        return free[p]>=r['policy_floor'] and free[v]>=r['vision_floor']
    return free[p]>=lim['split_policy'] and free[v]>=(lim['split_vision_dual'] if v==1 else lim['split_vision'])


def eligible(key,window,lim):
    if len(window)!=lim['window']:return False
    if key!=(0,1):
        return all(sum(s)<len(window)*lim['mean_util'] for s in zip(*window))
    r=lim['priority_01']
    pu,vu,pm,vm=zip(*window)
    n=len(window)
    return (sum(pu)<n*r['policy_mean_util'] and sum(vu)<n*r['vision_mean_util']
            and pm[-1]>=r['policy_launch'] and vm[-1]>=r['vision_launch']
            and sum(pm)>=n*r['policy_mean'] and sum(vm)>=n*r['vision_launch'])


def advancing(record,lim,secondary):
    if record.get('stage')!='running':return False
    age=time.time()-record['time' if secondary else 't']
    if age<lim['secondary_age' if secondary else 'main_age']:return False
    info=record['current'] if secondary else record
    path=Path(info['run'])/'prefix.jsonl'
    guard=lim['shared_01']
    if (not path.is_file() or time.time()-path.stat().st_mtime>
            guard['secondary_recent' if secondary else 'main_recent']):return False
    with path.open('rb') as f:
        return all(f.readline().endswith(b'\n') for _ in range(guard['min_actions']))


def stable_split(state,jobs,snap,own,slot,lim):
    # Additional split only when both older batches are actually serving
    # stable episodes. Never compete with them for a cold start.
    if slot and (slot.gpu,slot.vision_gpu)!=(0,1):return None
    prior0,prior1=jobs[RUNS[3]],jobs[RUNS[2]]
    if prior0.get('gpu')!=0 or prior1.get('gpu')!=1:return None
    if any(q['stage'] not in DONE and
           (q.get('gpu') in (0,1) or q.get('vision') in (0,1))
           for k,q in jobs.items() if k not in RUNS[2:4]):return None
    guard=lim['shared_01']
    pm,pu=snap[0]
    vm,vu=snap[1]
    vm+=min(own,lim['vision_peak'])
    if (pm<guard['policy_floor'] or vm<guard['vision_floor'] or
        pm-guard['policy_budget']<10240 or vm-lim['vision_peak']<12288):return None
    if not all(advancing(q,lim,True) for q in (prior0,prior1)):return None
    lanes=[v for k,v in state['workers'].items() if k!='batch'
           and v.get('physical_gpu',v.get('gpu')) in (0,1)]
    if (Counter(v.get('physical_gpu',v.get('gpu')) for v in lanes)!={0:1,1:2}
            or not all(advancing(v,lim,False) for v in lanes)):return None
    return pu,vu,pm,vm


def spare_two(state,jobs,snap,own,slot,lim):
    # Exactly the former idle P0 window. Neither the idle docking queue
    # (>=15872 MiB) nor the primary queue (>=16384 MiB) fits in this gap.
    if slot and (slot.gpu,slot.vision_gpu)!=(2,2):return False
    guard=lim['idle2']
    lane=state['workers']['2']
    if lane['stage']!='waiting_resources' or not 0<=time.time()-lane['t']<=guard['max_age']:
        return False
    if any(k not in ('batch','2') and v.get('physical_gpu',v.get('gpu'))==2
           and v['stage']!='waiting_resources' for k,v in state['workers'].items()):return False
    busy={q.get(k) for q in jobs.values() if q['stage'] not in DONE for k in ('gpu','vision')}
    if 2 in busy:return False
    joint=jobs[RUNS[4]]
    if joint['stage'] not in DONE and joint['stage']!='waiting_p0':
        if joint['stage']!='waiting_resources' or joint.get('sample'):return False
        if not slot and any(g not in busy and snap[g][0]>=19456 and snap[g][1]<70
                            for g in (0,3)):return False
    m,u=snap[2]
    return (0<=u<=guard['max_util'] and guard['cold']<=m+own<guard['upper']
            and m>=guard['warm']+max(0,lim['vision_peak']-own))


def available(slot):
    lim=b.LIMITS
    if slot and time.time()-slot.start>lim['max_warm_s']:
        return {},{}
    mem=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                 if s.startswith('MemAvailable:')))/2**20
    if (mem<lim['memory'] or os.getloadavg()[0]>lim['load']
        or b.shutil.disk_usage(b.R).free/2**30<lim['disk']
        or b.shutil.disk_usage('/dev/shm').free/2**30<lim['shm']
        or not b.live.services.ready(14181,'gdino')):
        return {},{}
    state=read(b.MAIN/'progress.json')
    jobs={name:read(b.R/name/'progress.json') for name in RUNS}
    used={q.get(key)for q in jobs.values() if q['stage'] not in DONE for key in ('gpu','vision')}
    own=0
    if slot:
        split.VISION=slot.vision_gpu
        own=split.vision_usage(slot)
    gpu=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
              '--format=csv,noheader,nounits'],text=True,timeout=15)
    snap={g:(m,u)for g,m,u in (map(int,line.split(',')) for line in gpu.splitlines())}
    free={}
    for g in lim['gpu_order']:
        if g not in snap or g in used:continue
        lanes=[v for k,v in state['workers'].items()if k!='batch' and v.get('physical_gpu',v['gpu'])==g]
        complete=state.get('complete') or state['stage']=='complete'
        if not complete and (len(lanes)!=(2 if g==1 else 1) or any(
               v['stage']!='running' or time.time()-v['t']<lim['main_age'] for v in lanes)):
            continue
        m,u=snap[g]
        credit=min(own,lim['vision_peak']) if slot and slot.vision_gpu==g else 0
        total=m+credit
        # Older reservation windows win even during warmup.
        if any(q['stage'] not in DONE and q.get('gpu') is None and g in allowed
                and q.get('preferred') in (None,g) and total>=threshold
                for name,allowed,threshold in prior.native.d.BOOKS for q in [jobs[name]]):
            continue
        if jobs[RUNS[4]]['stage']=='waiting_resources' and g in (0,3) and total>=19456:
            continue
        if jobs[RUNS[5]]['stage']=='waiting_resources' and total>=(17920 if g==0 else 21504):
            continue
        if jobs[RUNS[6]]['stage'] not in DONE and total>=(16896 if g==3 else 17920):
            continue
        free[g]=total
    # Use only single-lane cards for the additional policy. The second device
    # if needed holds isolated vision only, never another policy on a dual lane.
    choices={}
    for p in free:
        if p==1 and not complete:continue
        for v in free:
            if slot and (p,v)!=(slot.gpu,slot.vision_gpu):continue
            if v==p:
                if free[p]<lim['cold'] or snap[p][0]<lim['warm']:continue
            elif not fits_pair(p,v,free,lim):
                continue
            choices[(p,v)]=snap[p][1],snap[v][1]
            if (p,v)==(0,1):
                choices[(p,v)]+=free[p],free[v]
    shared=stable_split(state,jobs,snap,own,slot,lim)
    if shared is not None:
        choices[(0,1)]=shared
    if spare_two(state,jobs,snap,own,slot,lim):
        choices[(2,2)]=snap[2][1],snap[2][1]
    return choices,snap


class Lane(b.Runner):
    def status(self,stage,**info):
        rows=list(self.pairs.values())
        state=dict(time=time.time(),stage=stage,pid=os.getpid(),current=self.active,commit=self.cfg['commit'],
            gpu=self.slot.gpu if self.slot else None,vision=self.slot.vision_gpu if self.slot else None,
            verified=len(self.done),pairs=len(rows),total=34,all=stats(rows),
            budget15=stats([r for r in rows if r['tier']=='budget']),
            success19=stats([r for r in rows if r['tier']!='budget']),**info)
        b.save(self.root/'progress.json',state)
        print(time.ctime(),stage,self.active,len(self.done),len(rows),info,flush=True)

    def admit(self,preferred):
        lim=b.LIMITS
        windows={}
        last=0
        while True:
            if self.slot and any(p.poll() is not None for p in self.slot.procs.values()):
                self.release()
                windows.clear()
            try:
                snapshot,sample=available(self.slot)
            except (OSError,ValueError,KeyError,sp.SubprocessError) as exc:
                print('resource check',repr(exc),flush=True)
                snapshot,sample={},{}
            if self.slot and not snapshot:
                self.release()
                windows.clear()
                self.status('waiting_resources',released=True,sample=sample)
                time.sleep(25)
                continue
            for key in list(windows):
                if key not in snapshot:del windows[key]
            for key,val in snapshot.items():
                windows.setdefault(key,deque(maxlen=lim['window'])).append(val)
            ready=[k for k,w in windows.items() if eligible(k,w,lim)]
            if ready:
                p,v=min(ready,key=lambda k:(k!=(2,2),k!=(0,1),k[0]!=k[1],k[0]!=preferred,
                                     max(sum(x[i] for x in windows[k]) for i in (0,1))))
                if self.slot:
                    self.status('admitted',sample=sample,window=list(windows[p,v]))
                    return
                split.POLICY,split.VISION=p,v
                self.slot=split.Split(self.root,p)
                self.slot.vision_gpu=v
                self.status('private_services',sample=sample,window=list(windows[p,v]))
                try:
                    # Release unused cached blocks in the private service only.
                    # Restore the policy allocator before spawning Habitat.
                    if (p,v)==(0,1) and lim['priority_01']['private_vision_no_cache']:
                        self.slot.env['PYTORCH_NO_CUDA_MEMORY_CACHING']='1'
                    self.slot.ready()
                    self.slot.env.pop('PYTORCH_NO_CUDA_MEMORY_CACHING',None)
                except (ValueError,TimeoutError,OSError,RuntimeError,sp.SubprocessError) as exc:
                    self.status('service_retry',error=repr(exc))
                    self.release()
                    time.sleep(90)
                windows.clear()
                continue
            if time.time()-last>=30:
                self.status('waiting_resources',sample=sample,consecutive={str(k):len(w)for k,w in windows.items()})
                last=time.time()
            time.sleep(5 if windows else 10)

    def execute(self):
        try:
            for r in self.cfg['rows']:
                uid=r['episode_uid']
                b.HOOKS=hooks(r)
                preferred=None
                for arm in r['order']:
                    try:
                        rec=self.submit(r,arm,preferred)
                        check(rec['uid']==uid and rec['arm']==arm and rec['hook']==b.HOOKS[arm],'arm')
                        check(read(Path(rec['path'])/'launch.json')['commit']==self.cfg['commit'],'pin')
                        self.done[(uid,arm)]=rec
                        preferred=rec['gpu']
                        self.status('verified')
                    finally:
                        self.release()
                self.pairs[uid]=compare(r,self.done[uid,'A'],self.done[uid,'B'])
                b.save(self.root/'pairs.json',self.pairs)
                self.status('paired')
            self.active={}
            b.write(self.root/'complete.json',self.pairs)
            self.status('complete')
        except BaseException:
            self.status('check_required',error=traceback.format_exc()[-1800:])
            raise


def main():
    os.nice(max(0,18-os.nice(0)))
    commit,dest=sys.argv[1:]
    cfg=setup(commit)
    print('preflight',commit,len(cfg['rows']),Counter(r['tier'] for r in cfg['rows']),available(None),flush=True)
    if dest=='--check':return
    root=Path(dest).resolve()
    check(root.parent==b.R and root.name.startswith('ch4_opportunity34_'),'destination')
    if root.exists():
        check(read(root/'plan.json')==cfg,'different run')
    else:
        root.mkdir()
        b.write(root/'plan.json',cfg)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/'complete.json').exists():return
        b.write(root/('start_%d.json'%time.time_ns()),dict(pid=os.getpid(),argv=sys.argv,cwd=os.getcwd(),
           hardware=sp.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True)))
        Lane(root,cfg).execute()


if __name__=='__main__':
    main()
