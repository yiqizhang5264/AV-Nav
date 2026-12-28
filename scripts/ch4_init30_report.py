"""Read the independent birth-scan experiment and emit one Markdown report per pair count."""
from collections import Counter
from pathlib import Path
import json
import os
import sys
import time


def count(rows):
    c = Counter((x['A'], x['B']) for x in rows)
    return (len(rows), c[1, 0]+c[1, 1], c[0, 1]+c[1, 1], c[0, 1], c[1, 0],
            c[0, 1]-c[1, 0], c[0, 0], c[1, 1])


def table(rows):
    n = len(rows)
    drops = [x for x in rows if x['group']=='10']
    wins = [x for x in rows if x['group']=='01']
    if n != len(drops)+len(wins) or len(set(x['uid'] for x in rows)) != n:
        raise ValueError('unexpected cohort')
    if not all(x['A'] in (0, 1) and x['B'] in (0, 1) for x in rows):
        raise ValueError('nonterminal results')
    aligned = [x for x in rows if x['transfer_at_fork']]
    text = ['# 出生扫视期间延迟主动复看的自然终局配对',
            f'已完成 {n}/30 对。A 为即时复看，B 在出生初始化结束后才允许复看动作。两组均用带目标类别的命名复核。每个回合从同一出生位姿独立运行至 STOP 或 500 步。仅纳入两臂均通过核验的回合。','']
    if not n:
        return '\n'.join(text+['目前没有完整配对，挽救数与退化数待定。'])
    text.extend([f'历史退化组已配对 {len(drops)}/27，B 成功 {count(drops)[2]} 个，其中 A 失败而 B 成功 {count(drops)[3]} 个。历史恢复组已配对 {len(wins)}/3，B 失败 {len(wins)-count(wins)[2]} 个，其中 A 成功而 B 失败 {count(wins)[4]} 个。',
                 '', '|样本|完成|A成功|B成功|A败B成|A成B败|净变化|均失败|均成功|',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for label, pop in [('历史退化',drops),('历史恢复',wins),('全部配对',rows),('首个分歧直接对应初始化接管且输入一致',aligned)]:
        text.append('|'+label+'|'+'|'.join(str(k) for k in count(pop))+'|')
    text.extend(['','|策略|SR|SPL|平均动作数|未触发正式复看|未调用主动语义复核|','|---|---:|---:|---:|---:|---:|'])
    mean=lambda k:sum(x[k] for x in rows)/n
    for a in 'AB':
        text.append('|{}|{:.2%}|{:.2%}|{:.1f}|{}|{}|'.format(
            a,mean(a),mean('spl_'+a),mean('step_'+a),sum(not x['triggers_'+a] for x in rows),
            sum(not x['reviews_'+a] for x in rows)))
    text.extend(['',f"在 B 执行出生扫视的时间段内，A 有 {sum(bool(x['A_early']) for x in rows)} 个回合发生接管。"
        f"两组第一次不同动作直接对应 A 接管，且截至该步所有观测哈希完全相同的有 {len(aligned)} 个。"
        "原有成败用于筛选样本。A 重跑本身也可能改变成败，不能把 B 相对历史的全部变化归因于延迟。样本经过筛选，结果不能外推至完整验证集。",'',
        '|回合|历史|A→B|步数A→B|首次分歧t|输入一致且对应干预|B停靠来源|',
        '|---|---|---|---|---|---|---|'])
    for x in sorted(rows,key=lambda w:w['group']):
        yes=lambda k:'成功' if k else '失败'
        text.append('|{}|{}|{}→{}|{}→{}|{}|{}|{}|'.format(x['uid'],
            '恢复' if x['group']=='01' else '退化',yes(x['A']),yes(x['B']),x['step_A'],x['step_B'],
            x['first_fork'] if x['first_fork'] is not None else '无','是' if x['transfer_at_fork'] else '否',x['terminal_B']))
    return '\n'.join(text+['','时间步 t 从 0 起计。来源见配对目录 pairs.csv 的 path_A 与 path_B。'])


def main(root, dst):
    dst.mkdir(exist_ok=True)
    plan=json.loads((root/'plan.json').read_bytes())
    required={x['episode_uid']:x['history'] for x in plan['rows']}
    assert len(required)==30 and Counter(required.values())=={'10':27,'01':3}
    while True:
        p=root/'pairs.json'
        data=json.loads(p.read_bytes()) if p.is_file() else {}
        assert all(k==x['uid'] and x['group']==required[k] for k,x in data.items())
        target=dst/('pairs_%02d.md'%len(data))
        if not target.exists():
            txt=table(list(data.values()))
            temp=target.with_suffix('.tmp')
            temp.write_text(txt, encoding='utf-8')
            temp.replace(target)
            print(time.ctime(),target,flush=True)
        st=json.loads((root/'progress.json').read_bytes())
        if len(data)==30 or st['stage'] in ('interrupted','needs_audit'):
            return
        if st['stage']=='complete' and len(data)<30:
            if st['completed_pairs']!=30:
                raise ValueError('unresolved pair')
            continue
        try:
            os.kill(st['pid'],0)
        except ProcessLookupError:
            return
        time.sleep(60)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
