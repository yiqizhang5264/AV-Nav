"""Incremental P0 B vs joint-docking C. No writes to parent queues or prior outcomes."""
from collections import deque
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import ch4_joint_split as js
import ch4_joint28_audit as audit

b,neg,split=js.b,js.joint.neg,js.split
src=js.joint.FROZEN
pilot=b.R/'ch4_jointdock65_20261231c'
PILOT='68a51a011a09f886ed962baa6bd9b4d9f9d6eb2d'
OLD='d281c0f5b559ce6a701ce63bb017ce651e44aa93'
SRC_SHA='a10009f29aac5c74eb34ebdbd0ac4894fc72c54fb249a82f7bc06321ba02a6e3'
HOOK=js.joint.HOOK
OLD_HOOK='ch4_early_live:install'
QUEUE=['ch4_init30_20261228a','ch4_assoc20_20261229a','ch4_negpairs_20261231a','ch4_p1pairs_20261231a']
DONE=('complete','needs_audit','interrupted','check_required')
read,save=b.read,b.save


def setup(commit):
    cfg0=read(src/'plan.json')
    b.require(b.sha(src/'plan.json')==SRC_SHA and cfg0['commit']==OLD and
              len({r['episode_uid'] for r in cfg0['rows']})==28,'frozen population changed')
    b.require(not subprocess.check_output(['git','diff','--name-only',PILOT,commit,'--','scripts',
                ':(exclude)scripts/ch4_joint28*.py'],cwd=b.HERE),'pilot policy changed')
    b.roster=lambda:cfg0['rows']
    b.HOOKS={'C':HOOK}
    b.PORTS=range(11403,12297,3)
    b.LIMITS.update(cold=19456,warm=12288,policy_free=12288,policy_queue_threshold=16384,
        vision_peak=6400,mean_util=[70,55],window=9,sample_seconds=5,primary_age=120,
        single_cold=24576,single_warm=18432)
    cfg=b.setup(commit)
    for k in ('seed','budget','env','supervisor','model','dataset','voxel','side_unknown_fraction'):
        b.require(cfg[k]==cfg0[k],'runtime difference '+k)
    for k,v in cfg0['sources'].items():
        b.require(b.sha(b.HERE/'scripts'/k)==v,'source drift '+k)
        cfg['sources'][k]=v
    for p in ['ch4_joint_live','ch4_joint_stance','ch4_joint28','ch4_joint28_audit',
              'ch4_binding_probe','ch4_joint_probe','ch4_joint_split','ch4_early_probe','ch4_conflict_probe']:
        cfg['sources'][p+'.py']=b.sha(b.HERE/'scripts'/(p+'.py'))
    cfg.update(source=str(src),parent_commit=OLD,pilot_commit=PILOT,batch='P0 B vs joint C',
            ordering='all verified B dock episodes and all B successes, failures first, exposed before bypass',
            devices='one private low priority slot, eligible split or single GPU, CPU Qwen',
            priority_after=QUEUE,source_manifest=SRC_SHA)
    neg.H['B']=HOOK
    def collect(*a,**kw):
        c=neg.collect(*a,**kw)
        c['arm']='C'
        return c
    b.live.collect=collect
    return cfg


def census(slot=None):
    lim=b.LIMITS
    memory=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()
                if x.startswith('MemAvailable:'))/2**20
    if (memory<lim['memory'] or b.shutil.disk_usage(b.R).free/2**30<lim['disk']
            or b.shutil.disk_usage('/dev/shm').free/2**30<lim['shm']
            or os.getloadavg()[0]>lim['load'] or not b.live.services.ready(14181,'gdino')):
        return {}
    main=read(b.MAIN/'progress.json')
    queues=[read(b.R/key/'progress.json') for key in QUEUE]
    init,assoc,p0,p1=queues
    busy={x.get('gpu') for x in queues if x['stage'] not in DONE}
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True,timeout=15)
    gpus={g:(m,u) for g,m,u in (map(int,line.split(',')) for line in raw.splitlines())}
    own=split.vision_usage(slot) if slot else 0
    def stable(g):
        if main['stage']=='complete':return True
        lanes=[v for k,v in main['workers'].items() if k!='batch' and v.get('physical_gpu',v.get('gpu'))==g]
        return len(lanes)==(2 if g==1 else 1) and all(x['stage']=='running' and
                   time.time()-x['t']>=lim['primary_age'] for x in lanes)
    def earlier(g,free):
        if g in busy:return True
        # Give an existing queue first refusal whenever its own admission rules can fit.
        def wants(q):
            return q['stage'] not in DONE and q.get('gpu') is None and q.get('preferred') in (None,g)
        if g in (0,3) and wants(init) and free>=28672:return True
        if g==1 and wants(p0):return True
        if g in (0,2,3) and wants(assoc) and free>=22528:
            if g==2 or init['stage'] in DONE or (init['stage']=='waiting_resources' and free<25600):
                return True
        if wants(p1) and free>=24576:
            reserved=((g in (0,3) and wants(init)) or (g in (0,2,3) and wants(assoc)) or
                      (g==1 and wants(p0)))
            if not reserved:return True
        return False
    pairs={}
    # Use a single GPU with room for both services only when the main lane is well
    # established. Split mode is for the gap below the main queue's cold threshold.
    for v,p in ((3,2),(0,2),(0,0),(3,3),(2,2),(1,1)):
        if slot and (v,p)!=(split.VISION,split.POLICY):continue
        if v not in gpus or p not in gpus or not stable(v):continue
        vf,vu=gpus[v];pf,pu=gpus[p]
        if earlier(v,vf+own) or p in busy:continue
        if v==p:
            if (vf+own<lim['single_cold'] or vf<lim['single_warm']+max(0,lim['vision_peak']-own)):
                continue
        else:
            lane=main['workers'].get(str(p),{})
            if lane.get('stage')!='waiting_resources' or time.time()-lane['t']>180:continue
            if not lim['policy_free']<=pf<lim['policy_queue_threshold']:continue
            if vf+own<lim['cold'] or vf<lim['warm']+max(0,lim['vision_peak']-own):continue
        pairs[(v,p)]=(vu,pu,vf,pf)
    return pairs


def verified(folder):
    receipts=sorted(folder.glob('attempt_*/verified.json'))
    if len(receipts)>1:raise ValueError('multiple terminals '+str(folder))
    return receipts[0] if receipts else None


class Runner(b.Runner):
    def __init__(self,root,cfg):
        super().__init__(root,cfg)
        self.cache={}
        self.state={}
        self.pilot=read(pilot/'result.json')
        self.last_scan=0

    def get(self,file,row,hook,commit):
        if file not in self.cache:
            self.cache[file]=audit.verify(file,row,hook,commit)
        return self.cache[file]

    def scan(self):
        source=read(src/'progress.json')
        rows={}; pending=[]; pairs={}
        for row in self.cfg['rows']:
            uid=row['episode_uid'];idx='%04d'%int(row['global_index'])
            entry=rows[uid]=dict(index=idx,category=row['target_category'],history=row['history'])
            receipt=verified(src/'episodes'/idx/'B')
            if not receipt or not (receipt.parent/'run/exit.json').exists():
                entry['status']='waiting_B'
                continue
            old=entry['B']=self.get(receipt,row,OLD_HOOK,OLD)
            if not audit.eligible(old):
                entry['status']='failed_without_active_dock'
                continue
            prior=uid==self.pilot['uid']
            cfile=(Path(self.pilot['path']).parent/'verified.json' if prior else
                   verified(self.root/'episodes'/idx/'C'))
            if cfile:
                new=entry['C']=self.get(cfile,row,HOOK,PILOT if prior else self.cfg['commit'])
                entry['status']='prior_pilot' if prior else 'paired'
                if uid not in self.pairs:self.pairs[uid]=audit.compare(old,new,prior)
                pairs[uid]=self.pairs[uid]
            elif uid in self.blocked:
                entry['status']='audit_required'
            else:
                entry['status']='queued'
                pending.append(row)
        pending.sort(key=lambda r:audit.priority(rows[r['episode_uid']]['B']))
        current=[v for v in pairs.values() if not v['prior']]
        B=[e['B']for e in rows.values() if 'B' in e]
        self.state=dict(total=28,B_verified=len(B),p0_pairs=source.get('completed_pairs'),
               p0_stage=source['stage'],B_success=sum(r['success']for r in B),
               B_failed_dock=[x['uid'] for x in B if x['entered'] and not x['success']],
               waiting_B=[uid for uid,r in rows.items() if r['status']=='waiting_B'],
               pending=[r['episode_uid'] for r in pending],blocked=self.blocked,
               new=audit.stats(current),active_controls=audit.stats([x for x in current if x['entered_B']]),
               bypass=audit.stats([x for x in current if not x['entered_B']]),
               including_pilot=audit.stats(list(pairs.values())))
        save(self.root/'screen.json',rows)
        save(self.root/'pairs.json',pairs)
        if pairs:
            f=self.root/'pairs.tmp'
            with f.open('w',encoding='utf-8-sig',newline='') as dest:
                w=csv.DictWriter(dest,fieldnames=list(next(iter(pairs.values()))))
                w.writeheader();w.writerows(pairs.values())
            f.replace(self.root/'pairs.csv')
        self.last_scan=time.time()
        return pending

    def status(self,stage,**extra):
        state=dict(self.state,stage=stage,time=time.time(),pid=os.getpid(),current=self.active,
                   gpu=self.slot.gpu if self.slot else None,vision=split.VISION if self.slot else None,**extra)
        save(self.root/'progress.json',state)
        print(time.ctime(),stage,state.get('B_verified'),state.get('new'),self.active,flush=True)

    def admit(self,preferred):
        lim=b.LIMITS
        windows={};start=last=0
        while True:
            if time.time()-self.last_scan>120:
                self.scan()
            try:
                snap=census(self.slot)
            except (OSError,ValueError,KeyError,subprocess.SubprocessError) as e:
                print('sample',repr(e),flush=True);snap={}
            if self.slot and (not snap or time.time()-start>360 or
                              any(p.poll() is not None for p in self.slot.procs.values())):
                self.release();windows.clear();last=0
                time.sleep(20)
                continue
            windows={key:windows.get(key,deque(maxlen=lim['window'])) for key in snap}
            chosen=None
            for key,w in windows.items():
                w.append(snap[key])
                if len(w)==lim['window'] and all(sum(v[i]for v in w)<len(w)*lim['mean_util'][i]for i in range(2)):
                    chosen=key
                    break
            if chosen:
                if self.slot:
                    self.status('admitted',samples=list(windows[chosen]))
                    return
                split.VISION,split.POLICY=chosen
                self.slot=split.Split(self.root,split.POLICY)
                self.status('private_services',samples=list(windows[chosen]))
                start=time.time()
                try:self.slot.ready()
                except (ValueError,TimeoutError,OSError,RuntimeError,subprocess.SubprocessError) as e:
                    self.status('service_retry',error=repr(e));self.release();time.sleep(70)
                windows.clear();last=time.time()
                continue
            if time.time()-last>120:
                self.status('warming' if self.slot else 'waiting_resources',sample={str(k):v for k,v in snap.items()})
                last=time.time()
            time.sleep(lim['sample_seconds'])

    def follow(self):
        if (self.root/'blocked.json').exists():self.blocked=read(self.root/'blocked.json')
        while True:
            pending=self.scan()
            self.active={}
            if not pending:
                if self.state['B_verified']==28 or self.state['p0_stage'] in DONE:
                    self.status('complete' if self.state['B_verified']==28 and not self.blocked else 'needs_audit')
                    return
                self.status('waiting_p0')
                time.sleep(120)
                continue
            row=pending[0]
            uid=row['episode_uid']
            try:
                c=self.submit(row,'C',None)
                b.require(c['uid']==uid and c['arm']=='C' and c['hook']==HOOK,'wrong C arm')
            except Exception:
                self.blocked[uid]=traceback.format_exc()[-1000:]
                save(self.root/'blocked.json',self.blocked)
                self.status('audit_required')
                if len(self.blocked)>=2:raise
            finally:
                self.release()
            self.active={}
            self.scan()
            self.status('updated')


def main():
    os.nice(max(0,15-os.nice(0)))
    commit,folder=sys.argv[1:]
    cfg=setup(commit)
    if folder=='--check':
        print(commit,'eligible resources',census())
        return
    root=Path(folder).resolve()
    b.require(root.parent==b.R and root.name.startswith('ch4_joint28_'),'unexpected run directory')
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/'plan.json').exists():b.write(root/'plan.json',cfg)
        b.require(read(root/'plan.json')==cfg,'configuration drift')
        b.write(root/('start_%d.json'%time.time_ns()),dict(argv=sys.argv,cwd=os.getcwd(),pid=os.getpid(),
            hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version',
                                              '--format=csv'],text=True)))
        runner=Runner(root,cfg)
        try:runner.follow()
        except BaseException:
            runner.status('interrupted',error=traceback.format_exc()[-1000:])
            raise


if __name__=='__main__':
    main()
