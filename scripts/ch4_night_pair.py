"""One low-priority serial pilot, independent of all upstream queues and totals."""
import fcntl
import os
from pathlib import Path
import subprocess as sp
import sys
import time
import traceback

import ch4_floorproof_run as admission

ARMS={'L':'ch4_relink:install','F':'ch4_floorproof:install'}
SNAP='59b33068ae80434d7a046fa692041810cebb7618e59c4f84a26a4c1b97fcb15b'
CUTOFF=1798846200 # 2027-01-02 07:30 +0800. No new admission after this time.

def cohort(a):
    b=a.b
    source=b.R/'ch4_night_evidence_20270102a'/'classified.jsonl'
    a.check(b.sha(source)==SNAP,'snapshot mismatch')
    group=[r for r in b.lines(source) if r['kind']=='main']
    archive={r['uid']:r for r in a.read(b.MAIN/'carryover.json')+b.lines(b.MAIN/'results.jsonl')[:737]}
    refs=a.read(b.MAIN/'comparison_reference.json')
    failures=sorted((r for r in group if r['low_stop'] and not r['success']),key=lambda r:r['steps'])
    positives=[r for r in group if r['old_below'] and r['success']]
    a.check(len(group)==len(archive)==1712 and len(failures)==2 and len(positives)==1,'frozen groups')
    rows=[]
    for i,r in enumerate([failures[0],positives[0],failures[1]]):
        uid=r['uid']
        ref=refs[uid]
        d=Path(r['run'])
        src=archive[uid]
        a.check(r['run']==src['path'] and ref['canonical_sha256']==r['sha'] and
                a.read(d/'identity.json')['episode_sha256']==r['sha'] and
                a.read(d/'executed.json')['executed_sha256']==src['action_sha256'] and
                a.read(b.live.check_spec(ref))['initial_fork'] is None,'wrong input '+uid)
        rows.append(dict(ref,old_run=r['run'],old_actions=src['action_sha256'],old_hook=src['hook'],
            old_spl=src['spl'],old_steps=src['steps'],old_stop=src['stop_source'],
            main_success=r['success'],tier='risk_control' if r['success'] else 'miss',
            order='LF' if i==1 else 'FL',scope='night_floor',
            history=str(r['original'])+str(r['success'])))
    return rows

def prepare(a,commit):
    b=a.b
    cfg=a.setup(commit)
    for k in ('reference','reference_arm','reference_commit'):
        cfg.pop(k)
    b.PORTS=range(38100,38997,3)
    b.HOOKS=dict(ARMS)
    cfg.update(hooks=dict(ARMS),rows=cohort(a),port_range=[b.PORTS.start,b.PORTS.stop],
               batch='Floor eligibility, two historical failed stops and one at-risk success. Natural terminal.',
               ordering='F then L for historical misses, reverse order for success',
               source='ch4_night_evidence_20270102a/classified.jsonl',source_sha256=SNAP,
               inherited_runtime=a.REFERENCE_PLAN,last_admission=CUTOFF)
    prev=b.live.collect
    def audit(*args,**kw):
        hook=kw['expected_hook']
        arm,=[key for key,x in ARMS.items() if x==hook]
        a.native.d.neg.H['B']=hook
        rec=prev(*args,**kw)
        ev=b.lines(Path(args[0] if args else kw['run'])/'active/events.jsonl')
        get=lambda tag:[z for z in ev if z['event']==tag]
        for c in get('native_joint_certificate'):
            if c.get('delayed'):
                a.verify_link(c,get,a.check)
        changes=get('floor_evidence')
        a.check(arm=='F' or not changes,'control contamination')
        rec.update(arm=arm,retire=[dict(t=z['t'],reason=z['reason'],before=z['before'],kept=z['kept'],
                 expired=z.get('expired_steps',[]),reuses=z.get('expired_reuses',[])) for z in changes])
        return rec
    b.live.collect=audit
    return cfg

def compare(b,results):
    l,f=results['L'],results['F']
    assert l['uid']==f['uid'] and l['hook']==ARMS['L'] and f['hook']==ARMS['F']
    x,y=[b.lines(Path(z['path'])/'prefix.jsonl') for z in (l,f)]
    assert x[0]['pre']==y[0]['pre']
    changes=[z['t'] for z in f['retire'] if z['before']>z['kept']]
    first=lambda k:next((i for i,(left,right) in enumerate(zip(x,y)) if left[k]!=right[k]),None)
    return dict(uid=l['uid'],primary=l['main_success'],control=l['success'],new=f['success'],
       steps_saved=l['steps']-f['steps'],spl_pp=100*(f['spl']-l['spl']),goal_retired=changes,
       first_pre=first('pre'),first_action=first('action'),same_gpu=l['gpu']==f['gpu'])

class NightClosed(Exception):
    pass

def main():
    os.nice(max(0,18-os.nice(0)))
    a=admission.configure()
    b=a.b
    commit,dst=sys.argv[1:]
    cfg=prepare(a,commit)
    print('plan',commit,[(r['episode_uid'],r['order']) for r in cfg['rows']],flush=True)
    if dst=='--check':
        return
    root=Path(dst).resolve()
    a.check(root.parent==b.R and root.name.startswith('ch4_night_pair_'),'invalid path')
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/'plan.json').exists():
            b.write(root/'plan.json',cfg)
        a.check(a.read(root/'plan.json')==cfg,'plan drift')
        if (root/'result.json').exists():
            return
        b.write(root/('start_%d.json'%time.time_ns()),dict(argv=sys.argv,pid=os.getpid(),cwd=os.getcwd(),
             hardware=sp.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True)))
        original=a.available
        def checked(slot,windows):
            if time.time()>=CUTOFF:
                raise NightClosed()
            return original(slot,windows)
        a.available=checked
        class Serial(a.Lane):
            def status(self,stage,**details):
                b.save(root/'progress.json',dict(time=time.time(),stage=stage,pid=os.getpid(),current=self.active,
                       gpu=self.slot.gpu if self.slot else None,verified=len(self.done),pairs=len(self.pairs),
                       commit=commit,**details))
                print(time.ctime(),stage,self.active,details,flush=True)
        runner=Serial(root,cfg)
        runner.pairs={}
        runner.done={}
        try:
            for row in cfg['rows']:
                pair={}
                uid=row['episode_uid']
                for arm in row['order']:
                    try:
                        rec=runner.submit(row,arm,None)
                    finally:
                        runner.release()
                    a.check(rec['uid']==uid and rec['arm']==arm,'terminal mismatch')
                    pair[arm]=rec
                    runner.done[(uid,arm)]=rec
                    runner.status('verified')
                runner.pairs[uid]=compare(b,pair)
                b.save(root/'pairs.json',runner.pairs)
                runner.status('paired')
            b.write(root/'result.json',runner.pairs)
            runner.status('complete')
        except NightClosed:
            runner.status('no_new_admissions')
        except BaseException:
            runner.status('check_required',error=traceback.format_exc()[-1200:])
            raise

if __name__=='__main__':
    main()
