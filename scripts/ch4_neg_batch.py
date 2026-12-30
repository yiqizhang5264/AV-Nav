"""One spare worker on GPU 1. The treatment is ch4_early_live from e093947."""
import csv
from collections import Counter
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import ch4_spare_probe as spare
import ch4_neg_cohort as cohort
import ch4_neg_metrics as metrics

b = spare.b
read, lines, check = b.read, b.lines, b.require
INDEX_SHA = '11208c8fb4d2c89b490583a524394b6c46fffb8f03c30c380f455b4025f1dc3f'
POLICY = 'e0939476a34c3df7e8afe7c9c53f801f9b844cda'
H = dict(A='ch4_conflict_live:install',B='ch4_early_live:install')
TAKEN = []


def roster():
    archive,hits=cohort.discover(b.R)
    check(cohort.digest(json.dumps(archive,sort_keys=True).encode())==INDEX_SHA,'source manifest changed')
    TAKEN[:]=archive
    refs=read(b.MAIN/'comparison_reference.json')
    rows=[]
    for r in hits:
        if r['anchor']:
            continue
        uid=r['uid']
        ref=refs[uid]
        home=Path(r['path'])
        check(read(b.live.check_spec(ref))['initial_fork'] is None and
              read(home/'identity.json')['episode_sha256']==ref['canonical_sha256'] and
              read(home/'executed.json')['executed_sha256']==r['actions'],'historical receipt '+uid)
        rows.append(dict(ref,history=str(int(ref['baseline_success']))+str(r['success']),
                         tier=r['tier'],scope=r['scope'],main_success=r['main_success'],old_run=r['path'],
                         old_actions=r['actions'],old_steps=r['steps'],old_hook=r['hook'],
                         old_spl=r['spl'],old_pairs=r['pairs'],old_log_sha=r['log_sha']))
    check(len(rows)==len({r['episode_uid'] for r in rows})==28,'cohort drift')
    # Interleave historical outcomes and rotate which arm runs first.
    ordered=[]
    for tier in ('independent','near','shared'):
        groups=[]
        for outcome in '01':
            g=sorted([r for r in rows if r['tier']==tier and r['history'][1]==outcome],
                     key=lambda r:(r['old_steps'],r['episode_uid']))
            for i,r in enumerate(g):
                r['order']='BA' if (i+int(outcome))%2==0 else 'AB'
            groups.append(g)
        for pair in itertools.zip_longest(*groups):
            ordered.extend(x for x in pair if x is not None)
    return ordered


def collect(run,row,commit,chat,first,*,expected_hook):
    check(expected_hook in H.values(),'unexpected hook')
    b.audits.NAME=expected_hook
    b.audits.NAME_SHA=b.sha(b.HERE/'scripts'/(expected_hook.split(':')[0]+'.py'))
    rec=b.audits.collect(run,row,commit,chat,first,expected_hook=expected_hook)
    cfg=read(run/'birth.json')
    check(all(cfg['sources'].get(k)==v for k,v in read(b.MAIN/'queue.json')['policy_sources'].items()
              if k.endswith('.py')),'runtime dependencies')
    identity=read(run/'identity.json')
    old=read(Path(row['old_run'])/'identity.json')
    check(all(identity[k]==old[k] for k in ('scene','row_index','start_position','start_rotation',
                                           'episode_sha256','shard_sha256')),'wrong initial pose')
    ev=lines(run/'active/events.jsonl')
    get=lambda tag:[e for e in ev if e['event']==tag]
    check([e['t'] for e in get('review_yolo')]==list(range(rec['steps'])),'missing step')
    check(not get('init_delay_hold') and not get('init_delay_release'),'delayed initialization')
    exposures={e['t']:e for e in get('exposure')}
    obs={e['t']:e for e in get('obs')}
    for e in get('multi_binding'):
        t=e['t']
        check(len(obs[t]['boxes'])==e['n_boxes']>1 and t in exposures,'unbound trial')
        i=e['selected']
        if i is None:
            continue
        c=exposures[t]['check']
        check(e['reason']=='unique' and c.get('bound_index')==i==e['tracker'] and
              c['valid'] and e['scores'][i]['status']=='linked' and
              not any(q['possible'] for j,q in enumerate(e['scores'])if i!=j),'ambiguous approval')
    arm='A' if expected_hook==H['A'] else 'B'
    exits=get('early_review_exit')
    neg=get('negative_evidence')
    proofs=[e for e in neg if e['exit_review']]
    check([(e['t'],e['track'])for e in proofs]==[(e['t'],e['track'])for e in exits],'missing exit proof')
    check(all(e['proof']['reason']=='complementary' and min(e['proof']['surface']['coverage'])>=.2
              and e['proof']['baseline_m']>=.25-1e-5 for e in proofs),'invalid negative pair')
    skipped=sorted({e['t'] for e in get('signal') if 'negative_consensus' in str(e['info'])})
    if arm=='A':
        check(not neg and not exits and not skipped,'contaminated control')
    actions=lines(run/'prefix.jsonl')
    return dict(rec,arm=arm,old=int(row['history'][1]),scope=row['scope'],main_success=row['main_success'],
                tier=row['tier'],old_actions_equal=rec['action_sha256']==row['old_actions'],
                trigger_steps=[q['t']for q in get('trigger')],review_steps=[q['t']for q in get('review')],
                repeated=cohort.screen(ev),overrides=len(get('override')),exit_t=[e['t']for e in exits],
                exit_tracks=[e['track'] for e in exits],proofs=[e['proof'] for e in proofs],skip_t=skipped,
                negative_reasons=[e['proof']['reason']for e in neg],
                travel_m=sum(math.dist(p['gps'],q['gps']) for p,q in zip(actions,actions[1:])))


def compare(a,c):
    pair=metrics.compare(a,c)
    dirs=[Path(r['path']) for r in (a,c)]
    prefix,other=[lines(d/'prefix.jsonl') for d in dirs]
    arms=[lines(d/'active/events.jsonl') for d in dirs]
    check(read(dirs[0]/'identity.json')==read(dirs[1]/'identity.json'),'pair identity mismatch')
    t=next((i for i,(p,q) in enumerate(zip(prefix,other)) if p['action']!=q['action']),None)
    if t is None and len(prefix)!=len(other):
        t=min(len(prefix),len(other))
    step=next(iter(c['exit_t']),None)
    def before(i):
        per_frame=[(e['t'],e.get('boxes')) for e in arms[i] if e['event']=='obs' and e['t']<=step]
        calls=[(e['t'],e['request_sha']) for e in arms[i] if e['event']=='semantic_request' and e['t']<=step]
        decisions=[(e['t'],e['verdict'],e.get('result')) for e in arms[i] if e['event']=='review' and e['t']<=step]
        return per_frame,calls,decisions
    aligned=False
    if step is not None and (t is None or t>=step) and min(len(prefix),len(other))>step:
        aligned=(all(p['pre']==q['pre'] and p['gps']==q['gps'] for p,q in zip(prefix[:step+1],other[:step+1]))
                 and before(0)==before(1) and any(e['event']=='early_deferred' and
                 e['reason']=='semantic_negative' and e['t']==step and
                 e['track']==c['exit_tracks'][0] for e in arms[0]))
    return dict(pair,first_fork=t,aligned_exit=aligned,
                fork_before_exit=t is not None and (step is None or t<step),
                negative_reasons=c['negative_reasons'])


def setup(commit):
    b.HOOKS=H
    b.roster=roster
    b.LIMITS.update(gpu_order=[1],main_lanes={'1':2},main_age=120,cold=24576,warm=18432,
                    mean_util=60,window=9,reserve_init=28672)
    b.PORTS=range(32001,32697,3)
    b.census=spare.census
    b.compare=compare
    cfg=b.setup(commit)
    b.live.collect=collect
    check(not b.sp.check_output(['git','diff','--name-only',POLICY,commit,'--','scripts',
              ':(exclude)scripts/ch4_neg_*.py'],cwd=b.HERE),'non-audit code changed')
    for f in ('ch4_assoc20','ch4_spare_probe','ch4_revoke_probe','ch4_binding_live','ch4_revoke_live',
              'ch4_conflict_live','ch4_early_live','ch4_neg_cohort','ch4_neg_metrics','ch4_neg_batch'):
        cfg['sources'][f+'.py']=b.sha(b.HERE/'scripts'/(f+'.py'))
    cfg.update(source=INDEX_SHA,batch='frozen 1409+304 unique runs',frozen_at=cohort.CUT,
               ordering='non-overlapping 0.25m first; interleave old fail/success, short before long, AB/BA',
               algorithm=POLICY,devices=dict(policy=1,orientation=1,vision=1,qwen='cpu'))
    return cfg

class Runner(b.Runner):
    def status(self,stage,**details):
        rows=list(self.pairs.values())
        state=dict(stage=stage,time=time.time(),pid=os.getpid(),current=self.active,total=len(self.cfg['rows']),
                   verified=len(self.done),completed_pairs=len(rows),blocked=self.blocked,
                   gpu=self.slot.gpu if self.slot else None,**metrics.strata(rows),**details)
        b.save(self.root/'progress.json',state)
        if stage in ('paired','needs_audit','complete','interrupted','check_required'):
            f=self.root/'report.new'
            f.write_text(metrics.markdown(state,rows),encoding='utf-8')
            f.replace(self.root/'report.md')
        print(time.ctime(),stage,len(rows),self.active,details,flush=True)

    def admit(self,preferred):
        start=time.monotonic()
        def spare_only(warm):
            nonlocal start
            # Release idle private services after sustained contention between episodes.
            if not warm:
                start=time.monotonic()
            if warm and time.monotonic()-start>360:
                return {}
            return spare.census(warm)
        b.census=spare_only
        super().admit(preferred)


def main():
    os.nice(max(0,12-os.nice(0)))
    commit,folder=sys.argv[1:]
    cfg=setup(commit)
    print('preflight',commit,len(cfg['rows']),[(x['episode_uid'],x['tier'],x['order']) for x in cfg['rows']],
          b.census(False),flush=True)
    if folder=='--check':
        return
    root=Path(folder).resolve()
    check(root.parent==b.R and root.name.startswith('ch4_negpairs_'),'wrong directory')
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/'plan.json').exists():
            b.write(root/'plan.json',cfg)
        check(read(root/'plan.json')==cfg,'different experiment')
        if not (root/'screen.json').exists():
            b.write(root/'screen.json',TAKEN)
        check(read(root/'screen.json')==TAKEN,'archive mismatch')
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
