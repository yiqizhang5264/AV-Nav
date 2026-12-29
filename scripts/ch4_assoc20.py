"""Independent reset pairs for the frozen multi-mask audit cohort. Never dispatch a completed terminal again."""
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
INIT = R/'ch4_init30_20261228a'
DIGEST = '34827215296f78e05a67f6ee5905b08a6b324c1843c6035f640e34932a0f1dcf'
BATCH = '3ba34fa60de833c854fe4b0febadceefe9fce1d3e58a39f4f2e7289852f3c4dd'
SUP = R/'worktrees/ch4-name-main-551ce6f'
BASE = '2b2a8c5eed4e2029e02d0fe3fa6ba016f5f84a1f'
HOOKS = dict(A='ch4_name_live:install', B='ch4_multi_live:install')
sys.path.insert(0, str(SUP/'scripts'))
import ch4_live92 as live
import ch4_live92_metrics as audits
from ch4_live92 import read, write, require, sha, head
sys.path.insert(0, str(HERE/'scripts'))
LIMITS = dict(cold=22528, warm=15872, load=75, memory=135, disk=235, shm=55,
              main_age=120, mean_util=70, gpu_order=[2,3,0], window=9)
PORTS = range(15200,15998,3)


def lines(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def save(p, obj):
    tmp = p.with_suffix('.new')
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False))
    tmp.replace(p)


def roster():
    ref=read(MAIN/'comparison_reference.json')
    batch=lines(MAIN/'results.jsonl')[:198]
    def digest(names):
        return hashlib.sha256('\n'.join(names).encode()).hexdigest()
    require(digest(x['uid'] for x in batch)==BATCH and len({x['uid'] for x in batch})==198,
            'wrong parent batch')
    chosen=[]
    for x in batch:
        uid=x['uid']
        r=ref[uid]
        require(x['policy_commit']==BASE and x['hook']==HOOKS['A'], 'wrong historical version')
        h=str(int(r['baseline_success']))+str(int(x['success']))
        if h not in ('10','01'):continue
        d=Path(x['path'])
        events=lines(d/'active/events.jsonl')
        failures={e['t'] for e in events if e['event']=='station_failure' and e['reason']=='visibility'}
        counts={e['t']:len(e['boxes']) for e in events if e['event']=='obs'}
        miss=[(e['t'],counts[e['t']])for e in events if e['event']=='exposure' and
              e['check'].get('reason')=='no_unique_live_mask' and e['t'] in failures]
        if not miss:continue
        spec=live.check_spec(r)
        require(read(spec)['initial_fork'] is None and
                read(d/'identity.json')['episode_sha256']==r['canonical_sha256'] and
                read(d/'executed.json')['executed_sha256']==x['action_sha256'],'archive '+uid)
        chosen.append(dict(r,history=h,old_run=str(d),old_actions=x['action_sha256'],
                     old_steps=x['steps'],old_misses=[list(p) for p in miss],
                     multi=any(k>1 for _,k in miss)))
    require(digest(x['episode_uid'] for x in chosen)==DIGEST and
            Counter((x['history'],x['multi'])for x in chosen)==
            {('10',True):3,('01',True):4,('10',False):9,('01',False):4},'cohort mismatch')
    # Within each stratum put short pairs first; balance arm order by history.
    chosen.sort(key=lambda x:(not x['multi'],x['old_steps'],x['episode_uid']))
    order=Counter()
    for x in chosen:
        g=x['history']
        x['order']='BA' if order[g]%2==0 else 'AB'
        order[g]+=1
    return chosen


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
                **{'ch4_multi_live.py':sha(HERE/'scripts/ch4_multi_live.py')}),
                ordering='historical multi first, ascending steps, BA/AB within each historical group',
                model=q['model'],dataset=q['dataset'],voxel=.15,side_unknown_fraction=.005,
                env=live.ENV,limits=LIMITS,port_range=[PORTS.start,PORTS.stop],source=DIGEST,batch=BATCH,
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
    require(not get('init_delay_hold') and not get('init_delay_release'),'unexpected birth delay')
    selected=[]
    multi=get('multi_binding')
    obs={e['t']:e for e in get('obs')}
    exposures={e['t']:e for e in get('exposure')}
    if expected_hook==HOOKS['A']:require(not multi,'control contaminated')
    for e in multi:
        t=e['t']
        require(len(obs[t]['boxes'])==e['n_boxes']>1 and t in exposures,'unbound trial')
        i=e['selected']
        if i is None:continue
        check=exposures[t]['check']
        require(e['reason']=='unique' and check.get('bound_index')==i==e['tracker'] and
                check['valid'] and e['scores'][i]['status']=='linked' and
                not any(q['possible'] for j,q in enumerate(e['scores'])if i!=j),'ambiguous approval')
        selected.append(t)
    used=sorted({photo['t'] for event in get('review_request') for photo in event['views']
                 if photo['t'] in selected and event['t'] in steps('semantic_request')})
    return dict(x,history=row['history'],arm='B' if expected_hook==HOOKS['B'] else 'A',
                historical_multi=row['multi'],probes=steps('multi_binding'),selected=selected,
                selected_reviewed=used,overrides=len(get('override')),
                old_actions_equal=x['action_sha256']==row['old_actions'],
                failed_attempts=len(get('station_failure')),trigger_steps=steps('trigger'),
                review_steps=steps('semantic_request'))


def compare(a,b):
    require(a['uid']==b['uid'] and a['arm']=='A' and b['arm']=='B','pair')
    dirs=[Path(x['path']) for x in (a,b)]
    aa,bb=[lines(d/'prefix.jsonl') for d in dirs]
    t=next((i for i,(x,y) in enumerate(zip(aa,bb)) if x['action']!=y['action']),None)
    n=min(len(aa),len(bb)) if t is None else t+1
    same=all(aa[i]['pre']==bb[i]['pre'] for i in range(n))
    if t is None and len(aa)!=len(bb):t=n
    require(a['gpu']==b['gpu'],'pair changed GPU')
    first=next(iter(b['selected']),None)
    linked=first is not None and same and t is not None and first<=t
    # An aligned observation prefix is necessary but not sufficient for causality.
    matched=False
    if first is not None and same and (t is None or first<=t):
        matched=any(e['event']=='exposure' and e['t']==first and
                    e['check'].get('reason')=='no_unique_live_mask'
                    for e in lines(dirs[0]/'active/events.jsonl'))
    return dict(uid=a['uid'],group=a['history'],category=a['category'],
                A=a['success'],B=b['success'],delta=b['success']-a['success'],
                step_A=a['steps'],step_B=b['steps'],spl_A=a['spl'],spl_B=b['spl'],
                terminal_A=a['stop_source'],terminal_B=b['stop_source'],
                reason_A=a['reason'],reason_B=b['reason'],same_gpu=a['gpu']==b['gpu'],
                reviews_A=a['reviews'],reviews_B=b['reviews'],triggers_A=a['triggers'],
                triggers_B=b['triggers'],historical_multi=a['historical_multi'],
                multi_trials=b['probes'],bound=b['selected'],sent=b['selected_reviewed'],
                first_fork=t,same_obs=same,matched_control_rejection=matched,
                aligned_change=matched and linked,old_A_equal=a['old_actions_equal'],
                overrides_A=a['overrides'],overrides_B=b['overrides'],
                seconds_A=a['seconds'],seconds_B=b['seconds'],calls_A=a['qwen_calls'],calls_B=b['qwen_calls'],
                path_A=a['path'],path_B=b['path'])


def summary(pairs):
    counts=Counter((x['A'],x['B'])for x in pairs)
    out=dict(n=len(pairs),both_success=counts[1,1],both_failure=counts[0,0],
             rescued=counts[0,1],lost=counts[1,0],net=counts[0,1]-counts[1,0],
             multi_trials=sum(bool(x['multi_trials']) for x in pairs),
             accepted=sum(bool(x['bound']) for x in pairs),reviewed=sum(bool(x['sent']) for x in pairs),
             aligned_changes=sum(x['aligned_change'] for x in pairs),
             B_success=sum(x['B'] for x in pairs),B_failure=sum(1-x['B'] for x in pairs),
             identical_actions=sum(x['first_fork'] is None for x in pairs),
             historical_A_reproduced=sum(x['old_A_equal']for x in pairs))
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
    other=read(INIT/'progress.json')
    # The older experiment reserves 28 GiB for service startup. Leave all
    # eligible windows to it, including a 3 GiB guard band on shared lanes.
    pending=other['stage'] not in ('complete','needs_audit','interrupted')
    data=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                          '--format=csv,noheader,nounits'],text=True,timeout=20)
    allowed={}
    for s in data.splitlines():
        g,m,u=map(int,s.split(','))
        if g not in LIMITS['gpu_order'] or m<LIMITS['warm' if warm else 'cold']:continue
        if other.get('gpu')==g:continue
        if pending and g in (0,3):
            if not warm and (m>=25600 or other['stage']!='waiting_resources'):continue
            if warm and m>=21504 and other['stage']=='waiting_resources':continue
        lanes=[v for k,v in main['workers'].items() if k!='batch' and
               v.get('physical_gpu',v.get('gpu'))==g]
        if not main.get('complete') and main['stage']!='complete':
            if len(lanes)!=LIMITS.get('main_lanes',1) or any(
                    x['stage']!='running' or time.time()-x['t']<LIMITS['main_age'] for x in lanes):
                continue
        allowed[g]=(m,u)
    return allowed


def report(root,state,pairs):
    def ids(group,a,b):
        return '、'.join(x['uid'] for x in pairs
                         if x['group']==group and x['A']==a and x['B']==b) or '无'
    text=['# 多候选关联的自然终局配对评估','',
          time.strftime('%Y-%m-%d %H:%M:%S %Z'), '',
          'A 为前 198 集采用的原策略，B 只增加多候选空间关联。两臂均从出生位置运行至自然终局。',
          '以下统计仅使用双臂完成且校验通过的配对。历史退化和恢复根据原始 BeliefMapNav 与前 198 集对比划分。',
          '', '|分组|已配对|A 成功|B 成功|救回|新增退化|双失败|B 关联成功|送语义复核|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,key in [('历史退化 12','loss12'),('历史恢复 8','gain8'),('全部 20','overall'),
                      ('历史有多框 7','multi7'),('历史仅无框 13','no_box13')]:
        r=state[key]
        nums=[r['n'],r['lost']+r['both_success'],r['B_success'],r['rescued'],r['lost'],
              r['both_failure'],r['accepted'],r['reviewed']]
        text.append('|'+label+'|'+'|'.join(map(str,nums))+'|')
    text.extend(['','历史退化组中 A 失败而 B 成功的回合为 '+ids('10',0,1)+'。',
                 '历史恢复组中 A 成功而 B 失败的回合为 '+ids('01',1,0)+'。',
                 '历史恢复组中两次重评都失败的回合为 '+ids('01',0,0)+'。',
                 '', '后两行是对同一批回合的另一种分组。关联成功指至少有一次多框选中，送审按回合计。',
                 '若两臂在选中前已分叉或未发生关联，不应将终局差异直接归因于新机制。','',
                 '|回合|A→B|SPL A→B|步数 A→B|多框选中 t|首次动作差异 t|此前观测一致且对照拒绝|',
                 '|---|---|---|---|---|---|---|'])
    for x in pairs:
        text.append('|{uid}|{A}→{B}|{spl_A:.3f}→{spl_B:.3f}|{step_A}→{step_B}|{bound}|{first_fork}|{aligned_change}|'.format(**x))
    tmp=root/'report.new'
    tmp.write_text('\n'.join(text)+'\n',encoding='utf-8')
    tmp.replace(root/'report.md')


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
                   overall=summary(rows),loss12=summary([x for x in rows if x['group']=='10']),
                   gain8=summary([x for x in rows if x['group']=='01']),
                   multi7=summary([x for x in rows if x["historical_multi"]]),
                   no_box13=summary([x for x in rows if not x["historical_multi"]]),
                   gpu=self.slot.gpu if self.slot else None,**info)
        save(self.root/'progress.json',state)
        if stage in ('paired','complete','needs_audit','interrupted'):
            report(self.root,state,rows)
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
                windows={g:[] for g in LIMITS['gpu_order']}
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
                    del v[:-LIMITS['window']]
            if self.slot and self.slot.gpu not in snapshot:
                self.release()
                windows={g:[] for g in LIMITS['gpu_order']}
                time.sleep(20)
                continue
            eligible=[g for g,v in windows.items() if len(v)==LIMITS["window"] and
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
                except (ValueError,TimeoutError,OSError,RuntimeError) as exc:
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
        self.status('complete' if len(self.pairs)==len(self.cfg["rows"]) else 'needs_audit')


def main():
    commit=sys.argv[1]
    cfg=setup(commit)
    if sys.argv[2]=='--check':
        print('preflight',len(cfg['rows']),[(x['episode_uid'],x['order'])for x in cfg['rows'][:6]],census(False))
        return
    root=Path(sys.argv[2]).resolve()
    require(root.parent==R and root.name.startswith('ch4_assoc20_'),'unsafe path')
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
