"""D only. The older H archive, C queue and one D pilot are strictly read-only."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from collections import Counter

import ch4_native_probe as probe
import ch4_native14_metrics as metric

b, d = probe.b, probe.d
read, save, check = b.read, b.save, b.require
PILOT = b.R / 'ch4_native13_20270101b'
PILOT_SHA = '8aea30e463359cb0197a7d547f0792cbc5edf0b7044ebff4f5b4af39825469ee'


def setup(commit):
    check(b.sha(PILOT/'plan.json')==PILOT_SHA,'pilot changed')
    pilot = read(PILOT/'plan.json')
    ref = read(probe.SOURCE/'plan.json')
    uid = read(PILOT/'result.json')['uid']
    cfg = probe.prepare(commit,uid)
    for k,v in pilot['sources'].items():
        check(cfg['sources'][k]==v,'pilot implementation changed: '+k)
    for k in ('env','python','supervisor','dataset','model','voxel','budget','seed','side_unknown_fraction'):
        check(cfg[k]==pilot[k], 'pilot runtime drift '+k)
    rows = ref['rows']
    ids = {r['episode_uid']:r for r in rows}
    check(len(rows)==len(ids)==14 and Counter(r['tier'] for r in rows)=={'miss':7,'success':7},
          'incorrect groups')
    for row in rows:
        other=ids[row['matched']]
        check(other['matched']==row['episode_uid'] and other['tier']!=row['tier'] and
              other['target_category']==row['target_category'], 'invalid match')
        b.live.check_spec(row)
    for name in ('ch4_native14.py','ch4_native14_metrics.py'):
        cfg['sources'][name]=b.sha(b.HERE/'scripts'/name)
    b.HOOKS={'D':probe.HOOK}
    collector=b.live.collect
    def collect(*args,**kwargs):
        result=collector(*args,**kwargs)
        result['arm']='D'
        return result
    b.live.collect=collect
    cfg.update(hooks=b.HOOKS,rows=rows,pilot_uid=uid,pilot=str(PILOT),pilot_commit=pilot['commit'],
               pilot_sha=PILOT_SHA,batch='H archived, C active dock (existing), D native + active dock',
               ordering='frozen interleaved order, one D per UID including verified pilot',
               reuse='No submission for H, C or the pilot. Each independent D starts from reset.')
    return cfg


def get_control(row, sources):
    uid=row['episode_uid']
    file=sources.get(uid+'_C')
    if file:
        fp=Path(file)
    else:
        fp=d.j.verified(probe.SOURCE/'episodes'/('%04d'%int(row['global_index']))/'C')
    if not fp or not fp.is_file() or not (fp.parent/'exit.json').is_file():
        return None
    folder=fp.parent/'run'
    # ziup:58 may already have been assigned C by a prior experiment.
    launch=read(folder/'launch.json')
    check(launch['commit'] in (read(probe.SOURCE/'plan.json')['commit'], d.ANCHOR),
          'unapproved reference revision')
    return metric.outcome(row,folder,'C',d.ARMS['C'],launch['commit'])


def format_report(groups,stage):
    def fmt(x):return '—' if x is None else f'{x:+.2f}'
    out=['# 原生确认与主动确认统一停靠配对实验','',
         time.strftime('%Y-%m-%d %H:%M:%S %Z')+'　'+stage,'',
         'H 为筛选案例时的历史策略，含不同版本。C 为仅主动复核后支持联合停靠的上一版，D 为本次统一停靠。'
         '每个比较只计入两边均已通过终局校验的回合。历史失败与成功对照各 7 集。','',
         '|参照|样本|完成|成功数变化|转成功|转失败|平均少用动作|平均少走米数|SPL 差（百分点）|',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,summary in groups.items():
        for group,desc in [('miss','历史失败'),('success','历史成功'),('all','合计'),('both_success','两版均成功')]:
            s=summary[group]
            out.append(f"|{label}→D|{desc}|{s['n']}|{s['success_before']}→{s['success_after']}|"
                       f"{len(s['gains'])}|{len(s['losses'])}|{fmt(s['mean_saved'])}|"
                       f"{fmt(s['mean_saved_m'])}|{fmt(s['spl_pp'])}|")
        tot=summary['all']
    out+=['','动作数含 STOP。节省量按旧减新计算，SPL 按新减旧计算。提前误停也会降低动作数，'
          '需结合两版均成功的统计判断路径效率。H→D 的翻转不能归因于单一机制。'
          'C→D 还需核对接管前的观测、相同掩膜上的原生肯定和首次动作分叉。','']
    for label,summary in groups.items():
        s=summary['all']
        out += [f"## {label}→D",'', '转成功　'+('、'.join(s['gains']) or '暂无'),'',
                '转失败　'+('、'.join(s['losses']) or '暂无'),'',
                f"新策略中 {s['entered']} 集通过原生交接检查，{s['controlled']} 集实际执行联合停靠动作，"
                f"{s['native_joint_stops']} 集由该路径发出 STOP。",'',
                '该路径发出 STOP 后失败　'+('、'.join(s['failed_joint_stops']) or '暂无'),'']
    return '\n'.join(out)


class Runner(probe.Lane):
    def __init__(self,root,cfg):
        super().__init__(root,cfg)
        self.h,self.c,self.hist,self.modern={},{},{},{}
        self.reference_errors={}
        self.last_check=0.
        self.blocked=read(root/'blocked.json') if (root/'blocked.json').exists() else {}
        for r in cfg['rows']:
            self.h[r['episode_uid']]=metric.outcome(r,r['old_run'],'H',r['old_hook'])
        self.publish('preflight',force=True)

    def scan(self):
        sources=read(probe.SOURCE/'progress.json').get('sources',{})
        for r in self.cfg['rows']:
            u=r['episode_uid']
            if u not in self.done:
                pilot=u==self.cfg['pilot_uid']
                if pilot:
                    file=Path(read(PILOT/'result.json')['path']).parent/'verified.json'
                    check(read(file)==read(PILOT/'result.json'),'inconsistent pilot')
                else:
                    file=d.j.verified(self.root/'episodes'/('%04d'%int(r['global_index']))/'D')
                if not file:continue
                entry=metric.outcome(r,file.parent/'run','D',probe.HOOK,
                                     self.cfg['pilot_commit'] if pilot else self.cfg['commit'])
                self.hist[u]=metric.paired(self.h[u],entry,'H')
                self.done[u]=entry
            if u in self.modern:continue
            try:
                control=get_control(r,sources)
                if control is not None:
                    self.modern[u]=metric.paired(control,self.done[u],'C')
                    self.c[u]=control
                    self.reference_errors.pop(u,None)
            except (ValueError,KeyError,OSError) as exc:
                self.reference_errors[u]=str(exc)
        self.last_check=time.monotonic()

    def publish(self,stage,force=False,**details):
        if force or time.monotonic()-self.last_check>90:
            self.scan()
        groups={'H':metric.summarize(list(self.hist.values())),
                'C':metric.summarize(list(self.modern.values()))}
        status=dict(time=time.time(),stage=stage,pid=os.getpid(),current=self.active,
                    gpu=self.slot.gpu if self.slot else None,commit=self.cfg['commit'],total=14,
                    completed_D=len(self.done),new_terminals=len(self.done)-1,paired_C=len(self.modern),
                    history=groups['H'],previous=groups['C'],blocked=self.blocked,
                    reference_errors=self.reference_errors,**details)
        save(self.root/'historical_pairs.json',self.hist)
        save(self.root/'pairs.json',self.modern)
        save(self.root/'unified.json',self.done)
        tmp=self.root/'table.tmp'
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(next(iter(self.hist.values()))))
            w.writeheader()
            w.writerows([*self.hist.values(),*self.modern.values()])
        tmp.replace(self.root/'paired.csv')
        tmp=self.root/'report.tmp'
        tmp.write_text(format_report(groups,stage),encoding='utf-8')
        tmp.replace(self.root/'report.md')
        save(self.root/'progress.json',status)
        print(time.ctime(),stage,len(self.done),len(self.modern),self.active,details,flush=True)

    def status(self,stage,**details):
        self.publish(stage,**details)

    def execute(self):
        for row in self.cfg['rows']:
            uid=row['episode_uid']
            if uid in self.done or uid in self.blocked:continue
            try:
                result=self.submit(row,'D',None)
                check(result['hook']==probe.HOOK and result['arm']=='D' and result['uid']==uid,
                      'unexpected terminal')
            except Exception:
                self.blocked[uid]=traceback.format_exc()[-1400:]
                save(self.root/'blocked.json',self.blocked)
                if len(self.blocked)>=2:raise
            finally:
                self.release()
            self.active={}
            self.publish('updated',force=True)
        self.active={}
        while True:
            self.scan()
            if self.blocked or self.reference_errors or len(self.done)!=14:
                self.status('needs_audit')
                return
            if len(self.modern)==14:
                self.status('complete')
                return
            if read(probe.SOURCE/'progress.json')['stage'] in probe.DONE:
                self.status('missing_reference')
                return
            self.status('waiting_for_existing_C_only')
            time.sleep(180)


def main():
    os.nice(max(0,18-os.nice(0)))
    commit,dest=sys.argv[1:]
    cfg=setup(commit)
    if dest=='--check':
        import tempfile
        with tempfile.TemporaryDirectory(dir=b.R) as tmp:
            r=Runner(Path(tmp),cfg)
            check(len(r.hist)==len(r.modern)==1 and len(r.h)==14,'wrong pilot count')
            print('pilot',r.modern[cfg['pilot_uid']],'eligible',probe.census())
        return
    root=Path(dest).resolve()
    check(root.parent==b.R and root.name.startswith('ch4_native14_'),'unexpected path')
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/'plan.json').exists():
            b.write(root/'plan.json',cfg)
        check(read(root/'plan.json')==cfg,'refusing to mix configurations')
        b.write(root/('start_%d.json'%time.time_ns()),dict(argv=sys.argv,pid=os.getpid(),
                hardware=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version',
                            '--format=csv'],text=True),cwd=os.getcwd()))
        runner=Runner(root,cfg)
        try:
            runner.execute()
        except BaseException:
            runner.release()
            runner.publish('interrupted',error=traceback.format_exc()[-1200:])
            raise


if __name__=='__main__':
    main()
