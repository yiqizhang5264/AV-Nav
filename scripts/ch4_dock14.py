"""Frozen seven missed native stops and seven historical successes. One low priority worker."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import ch4_joint28 as j
import ch4_dock14_metrics as metrics

b,neg,audit=j.b,j.neg,j.audit
read,save,check=b.read,b.save,b.require
ANCHOR='77fb43e637cfc1510e7e83b0d081fde09c06e80c'
ARMS={'B':j.OLD_HOOK,'C':j.HOOK}
MISSES=('DYehNKdT76V:13','DYehNKdT76V:23','DYehNKdT76V:36','XB4GS9ShBRE:14',
        'bxsVRursffK:83','ziup5kvtCCR:31','ziup5kvtCCR:58')
PARTNERS=(29,5,12,25,81,38,51)
# Same scene, category, main hook and original baseline outcome. Prefer a prior
# active dock success when present, then match initial geodesic distance.
PRIOR='ch4_joint28_20261231a'
P1='ch4_p1pairs_20261231a'
BOOKS=[(j.QUEUE[0],(0,3),28672),(j.QUEUE[1],(0,2,3),22528),
       (j.QUEUE[2],(1,),24576),(P1,(0,1,2,3),24576),(PRIOR,(0,1,2,3),24576)]


def roster():
    refs=read(b.MAIN/'comparison_reference.json')
    archive=read(b.MAIN/'carryover.json')+b.lines(b.MAIN/'results.jsonl')[:670]
    old={x['uid']:x for x in archive}
    check(len(old)==len(archive)==1645,'population mismatch')
    rows=[]
    for i,(uid,partner) in enumerate(zip(MISSES,PARTNERS)):
        rec=old[uid]
        scene=uid.split(':')[0]
        def eligible(x):
            return x['uid'].split(':')[0]==scene and x['success'] and x['category']==rec['category'] and (
                    x['hook']==rec['hook'] and refs[x['uid']]['baseline_success']==refs[uid]['baseline_success'])
        shard=Path(read(Path(rec['path'])/'identity.json')['shard'])
        blob=shard.read_bytes()
        check(hashlib.sha256(blob).hexdigest()==refs[uid]['shard_sha256'],'dataset changed')
        ds=json.loads(gzip.decompress(blob))['episodes']
        def geo(key):return float(ds[int(key.split(':')[1])]['info']['geodesic_distance'])
        match=min(filter(eligible,archive),key=lambda x:(not x['stop_source'].endswith('_dock'),
                  abs(geo(x['uid'])-geo(uid)),x['uid']))['uid']
        check(match==scene+':'+str(partner),'match drift '+uid+' '+match)
        for target,other in [(uid,match),(match,uid)]:
            a=old[target];f=refs[target];d=Path(a['path'])
            check(read(b.live.check_spec(f))['initial_fork'] is None and
                  read(d/'identity.json')['episode_sha256']==f['canonical_sha256'] and
                  read(d/'executed.json')['executed_sha256']==a['action_sha256'],'source '+target)
            z=read(d/'executed.json')['actions']
            check((target==uid and not a['success'] and len(z)==500 and 0 not in z)
                  or (target==match and a['success'] and z[-1]==0),'archive terminal')
            rows.append(dict(f,history=str(int(f['baseline_success']))+str(int(a['success'])),
                   tier='miss' if target==uid else 'success',scope='dock14',matched=other,
                   old_run=str(d),main_success=int(a['success']),old_actions=a['action_sha256'],
                   old_hook=a['hook'],old_spl=a['spl'],old_steps=a['steps'],geodesic_m=geo(target),
                   old_stop=a['stop_source'],old_positives=a['positives'],
                   order='CB' if (i+int(a['success']))%2==0 else 'BC'))
    check(len(set(r['episode_uid']for r in rows))==14,'duplicate match')
    # Start with one previously exposed failure and one previously exposed success.
    # Alternate with controls. The case already assigned to joint28 is read from that queue.
    byid={x['episode_uid']:x for x in rows}
    order=(0,3,4,2,1,5,6);controls=(3,0,4,2,1,5,6)
    return [byid[k]for i,h in zip(order,controls)for k in (MISSES[i],byid[MISSES[h]]['matched'])]


def setup(commit):
    check(not subprocess.check_output(['git','diff','--name-only',ANCHOR,commit,'--','scripts',
          ':(exclude)scripts/ch4_dock14*.py',':(exclude)scripts/ch4_joint28_audit.py'],cwd=b.HERE),
          'policy changed')
    b.roster=roster
    b.HOOKS=ARMS
    b.PORTS=range(34200,34800,3)
    b.LIMITS.update(gpu_order=[1,3,0],window=9,main_age=120,mean_util=35,
                    cold=21504,warm=15104,vision_peak=6400,load=75,memory=140,shm=60)
    cfg=b.setup(commit)
    cfg0=read(j.src/'plan.json')
    for key in ('seed','budget','env','supervisor','model','dataset','voxel','side_unknown_fraction'):
        check(cfg[key]==cfg0[key],'runtime difference '+key)
    for k,v in cfg0['sources'].items():
        check(b.sha(b.HERE/'scripts'/k)==v,'source drift '+k)
        cfg['sources'][k]=v
    for name in ['ch4_joint_live','ch4_joint_stance','ch4_joint28','ch4_joint28_audit','ch4_dock14',
                 'ch4_dock14_metrics','ch4_binding_probe','ch4_joint_probe','ch4_joint_split']:
        cfg['sources'][name+'.py']=b.sha(b.HERE/'scripts'/(name+'.py'))
    cfg.update(source='main 975 + first 670 results, seven native stop failures',
               batch='14 P0 vs P0 plus dual-cloud active docking',
               ordering='interleaved cases and matched successes with balanced BC/CB',
               anchor=ANCHOR,devices='one surplus slot, CPU Qwen, private vision, no GPU 2')
    # Use the same verification as the frozen P0 worker for *both* arms.
    neg.H['B']=ARMS['B']
    def collect(*args,expected_hook,**kw):
        neg.H['B']=expected_hook
        rec=neg.collect(*args,expected_hook=expected_hook,**kw)
        rec['arm']=next(k for k,v in ARMS.items() if v==expected_hook)
        return rec
    b.live.collect=collect
    return cfg


def census(slot):
    lim=b.LIMITS
    mem=int(next(s.split()[1]for s in Path('/proc/meminfo').read_text().splitlines()
                 if s.startswith('MemAvailable:')))/2**20
    if (mem<lim['memory'] or b.shutil.disk_usage(b.R).free/2**30<lim['disk'] or
         b.shutil.disk_usage('/dev/shm').free/2**30<lim['shm'] or os.getloadavg()[0]>lim['load']
         or not b.live.services.ready(14181,'gdino')):return {}
    main=read(b.MAIN/'progress.json')
    queues=[]
    for name,allowed,threshold in BOOKS:
        q=read(b.R/name/'progress.json')
        devices=set(v for v in (q.get('gpu'),q.get('vision')) if isinstance(v,int))
        queues.append((q['stage'],devices,allowed,threshold,q.get('preferred'),time.time()-q['time']))
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True,timeout=15)
    own=j.split.vision_usage(slot)if slot else 0
    ans={}
    for line in raw.splitlines():
        g,free,u=map(int,line.split(','))
        if g not in lim['gpu_order'] or (slot and g!=slot.gpu):continue
        lanes=[v for h,v in main['workers'].items()if h!='batch' and v.get('physical_gpu',v['gpu'])==g]
        stable=main['stage']=='complete' or (len(lanes)==(2 if g==1 else 1)and all(
               v['stage']=='running' and time.time()-v['t']>=lim['main_age']for v in lanes))
        if metrics.allow(g,free,own,stable,queues):ans[g]=(free,u)
    return ans


class Runner(b.Runner):
    def __init__(self,root,cfg):
        super().__init__(root,cfg)
        self.cache={}
        self.sources={}
        self.group={}
        self.last=0

    def status(self,stage,**info):
        pairs=list(self.pairs.values())
        out=dict(stage=stage,time=time.time(),pid=os.getpid(),commit=self.cfg['commit'],
                 current=self.active,gpu=self.slot.gpu if self.slot else None,
                 verified=len(self.done),total=14,completed_pairs=len(pairs),
                 miss=metrics.summarize(pairs,'miss'),success=metrics.summarize(pairs,'success'),
                 sources=self.sources,blocked=self.blocked,**info)
        save(self.root/'progress.json',out)
        print(time.ctime(),stage,len(pairs),self.active,info,flush=True)

    def admit(self,preferred):
        start=time.monotonic()
        def check_slot(warm):
            nonlocal start
            if warm and time.monotonic()-start>360:return {}
            if not warm:start=time.monotonic()
            if self.slot:j.split.VISION=self.slot.gpu
            cells=census(self.slot)
            if time.time()-self.last>120:self.scan();self.last=time.time()
            return cells
        b.census=check_slot
        super().admit(preferred)

    def external(self,r,arm):
        key=r['episode_uid'];idx='%04d'%int(r['global_index'])
        if key==MISSES[-1]:
            # Already assigned to P0 and joint28. Do not start either of their jobs twice.
            folder=j.src if arm=='B' else b.R/PRIOR
            return j.verified(folder/'episodes'/idx/arm),j.OLD if arm=='B' else ANCHOR
        return None,None

    def scan(self):
        todo=[]
        for row in self.cfg['rows']:
            uid=row['episode_uid']
            for arm in row['order']:
                key=(uid,arm)
                if key in self.done:continue
                folder=self.root/'episodes'/('%04d'%int(row['global_index']))/arm
                file=j.verified(folder)
                commit=self.cfg['commit']
                if not file:file,commit=self.external(row,arm)
                if file and (file.parent/'exit.json').exists():
                    check(read(file.parent/'exit.json')['code']==0,'terminal process failure')
                    rec=audit.verify(file,row,ARMS[arm],commit)
                    check(arm!='B' or not rec['joint'],'contamination')
                    self.done[key]=rec
                    self.sources[uid+'_'+arm]=str(file)
                elif uid+arm not in self.blocked:
                    if uid==MISSES[-1]:
                        # joint28 skips only a failed P0 terminal without any dock entry.
                        old=self.done.get((uid,'B'))
                        if arm=='B' or not old or audit.eligible(old):continue
                    todo.append((row,arm))
            if uid in self.pairs or not all((uid,a) in self.done for a in ARMS):continue
            ref,test=(self.done[(uid,a)] for a in ARMS)
            r=audit.compare(ref,test)
            executed=read(Path(test['path'])/'executed.json')['actions']
            r.update(metrics.pair_flags(row,r,executed,test['approved']))
            r.update(historical_hook=row['old_hook'],historical_stop=row['old_stop'],
                     old_spl=row['old_spl'],old_steps=row['old_steps'],B_terminal=ref['stop_source'],
                     C_terminal=test['stop_source'],old_matches_B=ref['action_sha256']==row['old_actions'],
                     entered_C=test['entered'],joint_events=test['joint'])
            self.pairs[uid]=r
        save(self.root/'pairs.json',self.pairs)
        save(self.root/'arms.json',{k+'_'+arm:v for (k,arm),v in self.done.items()})
        return todo

    def execute(self):
        if (self.root/'blocked.json').exists():self.blocked=read(self.root/'blocked.json')
        while True:
            todo=self.scan()
            self.active={}
            if not todo:
                if len(self.pairs)==14 or self.blocked:
                    self.status('complete' if len(self.pairs)==14 else 'needs_audit')
                    return
                self.status('waiting_existing_pair')
                time.sleep(120)
                continue
            row,arm=todo[0]
            uid=row['episode_uid']
            try:
                rec=self.submit(row,arm,None)
                check(rec['uid']==uid and rec['arm']==arm and rec['hook']==ARMS[arm],'hook mismatch')
            except Exception:
                self.blocked[uid+arm]=traceback.format_exc()[-1200:]
                save(self.root/'blocked.json',self.blocked)
                if len(self.blocked)>=2 or not self.done:raise
            finally:self.release()
            self.active={}
            self.scan()
            self.status('updated')


def main():
    os.nice(max(0,18-os.nice(0)))
    commit,folder=sys.argv[1:]
    cfg=setup(commit)
    if folder=='--check':
        print('verified',commit,[(r['episode_uid'],r['order'])for r in cfg['rows']],census(None))
        return
    root=Path(folder).resolve()
    check(root.parent==b.R and root.name.startswith('ch4_dock14_'),'bad output directory')
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/'plan.json').exists():b.write(root/'plan.json',cfg)
        check(read(root/'plan.json')==cfg,'stored plan changed')
        b.write(root/('start_%d.json'%time.time_ns()),dict(argv=sys.argv,cwd=os.getcwd(),pid=os.getpid(),
          hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True)))
        runner=Runner(root,cfg)
        try:runner.execute()
        except BaseException:
            runner.status('interrupted',error=traceback.format_exc()[-1200:])
            raise

if __name__=='__main__':main()
