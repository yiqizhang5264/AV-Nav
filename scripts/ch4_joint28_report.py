"""Low-I/O postprocessing of the frozen, incrementally completed B/C pairs."""
import csv
import json
import os
import sys
from pathlib import Path
import time
import ch4_joint28_audit as audit


def dump(path,body):
    tmp=path.with_suffix('.new')
    tmp.write_text(body, encoding='utf8')
    tmp.replace(path)


def markdown(rows, pairs):
    fresh=[x for x in pairs.values() if not x['prior']]
    old=[x['B']for x in rows.values() if 'B' in x]
    n=len(old)
    failed=[x for x in old if not x['success']]
    exposed=[x for x in failed if x['entered']]
    text=['# P0 队列中的停靠失败与成功回归检查','',time.strftime('%F %T %Z'),'',
          'B 为保留 P0 的旧停靠策略，C 只修改主动确认后的停靠位置选择。B 和 C 均从出生点自主运行至 STOP 或 500 步。已完成的先导案例单列，不重复评估。其他旧版实验不充当 B。','',
          f'28 集中已有 {n} 集取得经核验的 B 组终局，其中失败 {len(failed)} 集，进入主动停靠后失败 {len(exposed)} 集。进入停靠只是筛查条件，仍需核对首次分叉和终局。','',
          '|分组|完成|B 失败|救回|B 成功|退化|平均节省步数|SPL 变化（百分点）|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    groups={'新增配对':fresh,'其中 B 进入停靠':[x for x in fresh if x['entered_B']],
            '其中 B 未进入停靠':[x for x in fresh if not x['entered_B']],
            '先导案例':[x for x in pairs.values() if x['prior']]}
    stats={k:audit.stats(v)for k,v in groups.items()}
    for label,d in stats.items():
        text.append('|'+label+'|'+'|'.join(str(d[k])for k in ('n','fail_B','rescued','success_B','lost'))+
                    ('|%+.2f|%+.2f|'%(d['saved'],d['spl_pp']) if d['n'] else '|—|—|'))
    text+=['','首次行动分叉前须核对观测。若两种策略发出相同动作，但已进入不同的控制状态，比较证据只截至首次联合规划，避免把随后新增的停靠检查误作先前的差异。即使分叉对齐，也应结合每集的停靠原因解释结果。','',
           '|回合|B 结果|B 停靠事件|C 结果|步数 B→C|首次联合规划|首次动作差异|首次观测差异|停靠分叉对齐|',
           '|---|---|---|---|---|---:|---:|---:|---|']
    def mark(n):
        return '—' if n is None else str(n)
    result=lambda n:'成功' if n else '失败'
    for uid,row in rows.items():
        status=row['status']
        if 'B' not in row:
            text.append(f'|{uid}|等待 P0|—|—|—|—|—|—|—|')
            continue
        ref=row['B']
        ev=', '.join('t'+str(e['t'])+' '+e['reason']for e in ref['exits'])
        ev=ev or ('通过' if ref['approved'] else '未进入' if not ref['entered'] else '待检查')
        if uid in pairs:
            p=pairs[uid]
            label=result(p['C'])+('（先导）' if p['prior'] else '')
            align=('动作相同' if p['same_actions'] else '是' if p['aligned_dock_fork'] else '需核查')
            details=f"{label}|{p['steps_B']}→{p['steps_C']}|"+'|'.join(mark(p[k])for k in
                    ('first_joint','first_action','first_pre'))+'|'+align
        else:
            details={'queued':'待完成','audit_required':'待审计','failed_without_active_dock':'不纳入'}.get(status,status)+'|—|—|—|—|—'
        text.append('|'+uid+'|'+result(ref['success'])+'|'+ev+'|'+details+'|')
    text+=['','shared_distance_veto 表示共享表面距离单独否决了停车。dock_route_exhausted 表示规划或执行未能继续，需要结合实际步长及控制日志查明原因。未进入主动停靠的成功回合属于对照，不能给联合规划记功。','']
    return '\n'.join(text),stats


def main():
    os.nice(max(0,18-os.nice(0)))
    src=Path(sys.argv[1]).resolve()
    out=src/'analysis'
    out.mkdir(exist_ok=True)
    cache={};previous=None
    while True:
        state=audit.read(src/'progress.json')
        data=src/'screen.json'
        if previous!=data.stat().st_mtime_ns:
            previous=data.stat().st_mtime_ns
            rows=audit.read(data)
            for uid,row in rows.items():
                if uid not in cache and 'C' in row:
                    cache[uid]=audit.compare(row['B'],row['C'],row['status']=='prior_pilot')
            report,stats=markdown(rows,cache)
            dump(out/'report.md',report)
            dump(out/'verified_pairs.json',json.dumps(dict(groups=stats,pairs=cache),ensure_ascii=False,indent=2))
            if cache:
                file=out/'verified_pairs.csv'
                with file.with_suffix('.tmp').open('w',newline='',encoding='utf-8-sig') as dest:
                    w=csv.DictWriter(dest,fieldnames=list(next(iter(cache.values()))))
                    w.writeheader(); w.writerows(cache.values())
                file.with_suffix('.tmp').replace(file)
        if state['stage']in ('complete','interrupted','needs_audit') or '--once' in sys.argv:
            break
        time.sleep(60)


if __name__=='__main__':
    main()
