"""Single isolated worker. P0-only vs P0 plus post-failure station arbitration."""
import fcntl
import math
import os
from pathlib import Path
import sys
import time
import traceback

import ch4_spare_probe as spare
import ch4_p1_cohort as cohort
import ch4_p1_metrics as metrics

b=spare.b
read, lines, check=b.read,b.lines,b.require
PARENT='d281c0f5b559ce6a701ce63bb017ce651e44aa93'
HOOKS={'A':'ch4_early_live:install','B':'ch4_p1:install'}
OTHER={'ch4_init30_20261228a':(0,3),'ch4_assoc20_20261229a':(2,3,0),
       'ch4_negpairs_20261231a':(1,)}


def collect(run,row,commit,chat,first,*,expected_hook):
    check(expected_hook in HOOKS.values(),'wrong hook')
    arm=next(k for k,v in HOOKS.items() if v==expected_hook)
    b.audits.NAME=expected_hook
    b.audits.NAME_SHA=b.sha(b.HERE/'scripts'/(expected_hook.split(':')[0]+'.py'))
    record=b.audits.collect(run,row,commit,chat,first,expected_hook=expected_hook)
    cfg=read(run/'birth.json')
    check(all(cfg['sources'].get(k)==v for k,v in read(b.MAIN/'queue.json')['policy_sources'].items()
              if k.endswith('.py')),'runtime dependencies')
    identity=read(run/'identity.json')
    old=read(Path(row['old_run'])/'identity.json')
    check(all(identity[k]==old[k] for k in ('scene','row_index','start_position','start_rotation',
                                          'episode_sha256','shard_sha256')),'wrong initial pose')
    events=lines(run/'active/events.jsonl')
    get=lambda tag:[e for e in events if e['event']==tag]
    check([e['t'] for e in get('review_yolo')]==list(range(record['steps'])),'missing step')
    check(not get('init_delay_hold') and not get('init_delay_release'),'delayed initialization')
    exposures={e['t']:e for e in get('exposure')}
    obs={e['t']:e for e in get('obs')}
    for e in get('multi_binding'):
        t=e['t']
        check(len(obs[t]['boxes'])==e['n_boxes']>1 and t in exposures,'unbound trial')
        i=e['selected']
        if i is not None:
            c=exposures[t]['check']
            check(e['reason']=='unique' and c.get('bound_index')==i==e['tracker'] and
                  c['valid'] and e['scores'][i]['status']=='linked' and
                  not any(q['possible'] for j,q in enumerate(e['scores'])if i!=j),'ambiguous approval')
    exits=get('early_review_exit')
    proofs=[e for e in get('negative_evidence') if e['exit_review']]
    check([(e['t'],e['track'])for e in proofs]==[(e['t'],e['track'])for e in exits],'P0 exit proof')
    check(all(e['proof']['reason']=='complementary' and min(e['proof']['surface']['coverage'])>=.2
              and e['proof']['baseline_m']>=.25-1e-5 for e in proofs),'invalid negative pair')
    decisions=get('p1_decision')
    check(arm=='B' or not decisions,'control contamination')
    check(all(e['decision'] in ('retry','switch','defer') and e['attempt'] in (2,3) and
              e['history'] and e['history'][-1]['t']<=e['t'] for e in decisions),'invalid P1 prefix')
    check(all(1<=e['attempt']<=3 for e in get('station_failure')),'failed station cap')
    check(sum(e['decision']=='defer' for e in decisions)==
          sum(e['reason']=='p1_deferred' for e in get('return_to_native')),'P1 handback mismatch')
    actions=lines(run/'prefix.jsonl')
    return dict(record,arm=arm,history=row['history'],old=int(row['history'][1]),scope=row['scope'],
                main_success=row['main_success'],tier=row['tier'],
                old_actions_equal=record['action_sha256']==row['old_actions'],
                trigger_steps=[q['t']for q in get('trigger')],review_steps=[q['t']for q in get('review')],
                overrides=len(get('override')),exit_t=[e['t']for e in exits],
                p1=[(e['t'],e['decision'],e['reason'])for e in decisions],
                travel_m=sum(math.dist(p['gps'],q['gps']) for p,q in zip(actions,actions[1:])))


def reserved(state,devices):
    if state['stage'] in ('complete','needs_audit','interrupted'):
        return set()
    if state.get('gpu') is not None:
        return {state['gpu']}
    if state.get('preferred') is not None:
        return {state['preferred']}
    return set(devices)


def census(warm):
    # Never compete for a GPU on which an older unassigned queue is waiting.
    skip=set()
    for name,devices in OTHER.items():
        skip.update(reserved(read(b.R/name/'progress.json'),devices))
    if skip.issuperset(b.LIMITS['gpu_order']):
        return {}
    return {g:v for g,v in spare.census(warm).items() if g not in skip}


def setup(commit,folder):
    spare.probe_root=folder
    b.HOOKS=HOOKS
    b.roster=lambda:cohort.roster(b)
    b.LIMITS.update(gpu_order=[2,0,3,1],main_lanes={'0':1,'1':2,'2':1,'3':1},
                    main_age=120,cold=24576,warm=18432,mean_util=60,window=9,reserve_init=28672)
    b.PORTS=range(14502,14997,3)
    b.census=census
    b.compare=metrics.compare
    cfg=b.setup(commit)
    b.live.collect=collect
    check(not b.sp.check_output(['git','diff','--name-only',PARENT,commit,'--','scripts',
              ':(exclude)scripts/ch4_p1*.py'],cwd=b.HERE),'existing live code changed')
    for name in ('ch4_assoc20','ch4_spare_probe','ch4_revoke_probe','ch4_binding_live','ch4_revoke_live',
                 'ch4_conflict_live','ch4_early_live','ch4_p1','ch4_p1_metrics','ch4_p1_cohort','ch4_p1_batch'):
        cfg['sources'][name+'.py']=b.sha(b.HERE/'scripts'/(name+'.py'))
    cfg.update(source=cohort.DIGEST,batch='352 station exhaustions, 31 regressions and 32 recoveries',
               frozen_at=cohort.CUT,ordering='interleaved historical strata, balanced AB/BA',
               control_parent=PARENT,devices='private vision + orientation and policy on same GPU, CPU chat',
               priority_after=list(OTHER),algorithm=commit)
    return cfg


class Runner(b.Runner):
    def status(self,stage,**details):
        rows=list(self.pairs.values())
        state=dict(stage=stage,time=time.time(),pid=os.getpid(),current=self.active,total=len(self.cfg['rows']),
                   verified=len(self.done),completed_pairs=len(rows),blocked=self.blocked,
                   gpu=self.slot.gpu if self.slot else None,**metrics.strata(rows),**details)
        b.save(self.root/'progress.json',state)
        if stage in ('paired','needs_audit','complete','interrupted','check_required') or not (self.root/'report.md').exists():
            f=self.root/'report.new'
            f.write_text(metrics.markdown(state,rows),encoding='utf-8')
            f.replace(self.root/'report.md')
        print(time.ctime(),stage,len(rows),self.active,details,flush=True)

    def admit(self,preferred):
        start=time.monotonic()
        def sample(warm):
            nonlocal start
            if not warm:
                start=time.monotonic()
            if warm and time.monotonic()-start>360:
                return {}
            return census(warm)
        b.census=sample
        super().admit(preferred)


def main():
    os.nice(max(0,15-os.nice(0)))
    commit,folder=sys.argv[1:]
    root=Path(folder).resolve()
    cfg=setup(commit,root)
    print('preflight',commit,cohort.DIGEST,len(cfg['rows']),cfg['rows'][0]['episode_uid'],census(False),flush=True)
    if folder=='--check':
        return
    check(root.parent==b.R and root.name.startswith('ch4_p1pairs_'),'wrong directory')
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/'plan.json').exists():
            b.write(root/'plan.json',cfg)
        check(read(root/'plan.json')==cfg,'different experiment')
        b.write(root/('start_%d.json'%time.time_ns()),dict(time=time.time(),argv=sys.argv,pid=os.getpid(),
                hardware=b.sp.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv'],text=True)))
        worker=Runner(root,cfg)
        try:
            worker.execute()
        except BaseException:
            worker.status('interrupted',error=traceback.format_exc()[-1000:])
            raise


if __name__=='__main__':
    main()
