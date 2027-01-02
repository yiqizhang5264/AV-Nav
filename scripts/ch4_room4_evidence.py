"""One-shot, passive adjudication for the four autonomous search runs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import ch4_room4_summary as obs

POLICY = '193a5b8ab61187a089bcc0dd865d049fca9ea672'
ARMS = dict(A='原排序', B='区域引导', C='原排序＋保持', D='区域引导＋保持')
PAIRS = [('A','B','区域引导'), ('C','D','保持下的区域引导'),
         ('A','C','短期保持'), ('B','D','区域引导下的短期保持')]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same(a,b):
    return math.dist(a,b) < 1e-4


def mark(t):
    return '—' if t is None else 't'+str(t)


def validate(root, arm, n):
    p = root/'episodes'/'0378'/arm/'attempt_01'
    log = list(obs.rows(p/'room.jsonl', None))
    header = log.pop(0)
    check((header['room'],header['hold']) == (arm in 'BD', arm in 'CD') and
          header['sa_seed'] == 100, 'wrong intervention')
    actions = list(obs.rows(p/'run/prefix.jsonl', None))
    check(len(actions) == n, 'action count')
    notes = {}
    for r in log:
        t, candidates = r['t'], r['candidates']
        frame = actions[t]
        x, z, y = frame['gps']
        check(t not in notes and same(r['xy'],[-y,-x]) and abs(z-r['z'])<1e-3, 'GPS or step mismatch')
        check(len(r['scores'])==len(r['sa'])==len(candidates) and
              any(same(r['selected'],pt) for pt in r['sa']), 'invalid frontier')
        check((arm in 'CD' or not r['held']) and
              (r['held'] or same(r['native'],r['selected'])), 'hold mismatch')
        # SA reorders the candidates. Reconstruct the actual input multiset.
        key = 'adjusted' if arm in 'BD' else 'raw'
        actual = sorted(zip(r['sa'],r['scores']))
        expected = sorted((e['xy'],e[key]) for e in candidates)
        for (xy, score), (pos, value) in zip(actual, expected):
            check(same(xy, pos) and math.isclose(score,value,rel_tol=.001,abs_tol=1.e-6),
                  'input score drift at '+mark(t))
        notes[t] = r
    return notes


def candidates(r):
    return sorted((p['xy'],p['raw'],p['yaw']) for p in r['candidates'])


def contrast(aa, bb, prefix):
    obs_fork = prefix['first_pre_t']
    act_fork = prefix['first_action_t']
    first = min([prefix['overlap']]+[v for v in (obs_fork, act_fork) if v is not None])
    out = dict(prefix)
    out['matched_choices'] = 0
    for t in sorted(set(aa) & set(bb)):
        if t > first or t == obs_fork:
            break
        a,b = aa[t],bb[t]
        native_a,native_b = candidates(a),candidates(b)
        if len(native_a)!=len(native_b) or a['call']!=b['call'] or any(
            not same(i[0],j[0]) or not math.isclose(i[1],j[1],rel_tol=1e-5,abs_tol=1e-6)
            or i[2]!=j[2] for i,j in zip(native_a,native_b)):
            out['first_unmatched_inputs'] = t
            break
        out['matched_choices'] += 1
        if not same(a['sa'][0],b['sa'][0]):
            out.setdefault('first_sa_change',t)
        if not same(a['selected'],b['selected']):
            out.setdefault('first_choice_change',t)
    return out


def report(root, token, arm_list, out):
    data = obs.summary(root,root.parent/obs.REFERENCE)
    logs = {}
    lines = ['# 4ok3usBNeis:61 区域语义与短期保持', '',
             '记录时间 '+time.strftime('%Y-%m-%d %T %Z')+'。已核验 '+str(len(arm_list))+' / 4 组。',
             '每组从出生点运行到 STOP 或 500 步。列出的动作前时间从 t0 开始。旧轨迹只作为独立参考。','',
             '|组别|E 首次出现|首次选 E|选 E 步数|保持改选 E 步数|最近距 E / m|进入 E 附近|成功|步数|SPL / %|',
             '|---|---|---|---:|---:|---:|---|---:|---:|---:|']
    for arm, title in ARMS.items():
        if arm not in arm_list:
            continue
        row = data['arms'][arm]
        check(row['status']=='verified', str(row))
        end = row['terminal']
        logs[arm] = validate(root,arm,end['steps'])
        e = row['E_frontier'] or {}
        near = row['nearest_E'] or {}
        first = e.get('first_candidate') or {}
        sel = e.get('selected_spans') or [[None]]
        fields = [arm+' '+title,mark(first.get('t')),mark(sel[0][0]),e.get('selected_steps',0),
                  e.get('held_steps',0),near.get('m','未到该层'),mark(row['first_reached_E_t']),
                  end['success'],end['steps'],format(100*end['spl'],'.2f')]
        lines.append('|'+'|'.join(map(str,fields))+'|')
    lines += ['', 'E 仅在离线按楼高 2.60±0.20 m、与历史位置 (1.15, −1.60) 相距不超过 0.50 m 判定。附近可能出现新前沿，坐标邻近不能证明前沿身份完全相同。到达并非成功条件，最终以 Habitat 成绩为准。', '',
              '## 配对差异', '','|新增因素|对比|共同输入下首次 SA 首点变化|共同输入下首次选点变化|首次动作差异|首次观测差异|成功差|节省步数|SPL 差 / 百分点|',
              '|---|---|---|---|---|---|---:|---:|---:|']
    for a,b,name in PAIRS:
        if not (a in logs and b in logs):
            continue
        u,v = [data['arms'][k]['terminal'] for k in (a,b)]
        which = a+'_vs_'+b
        comp = contrast(logs[a], logs[b], data['comparisons'][which])
        data['comparisons'][which] = comp
        fields = [name, b+' − '+a,mark(comp.get('first_sa_change')),mark(comp.get('first_choice_change')),
                  mark(comp['first_action_t']),mark(comp['first_pre_t']),v['success']-u['success'],
                  u['steps']-v['steps'],format(100*(v['spl']-u['spl']),'+.2f')]
        lines.append('|'+'|'.join(map(str,fields))+'|')
    lines += ['', '只在动作尚未分叉、动作前图像与位姿哈希相同的重叠段比较排序。原始候选、收益或最佳朝向不同即停止该段比较。分叉后只能解释各自的轨迹，不能把终局差异全部归于某一步。', '',
              '## 关键步记录','']
    for a,log in logs.items():
        lines += ['### '+a+' '+ARMS[a], '']
        row = data['arms'][a]
        end = row['terminal']
        lines.append('高层首次检测分数达到 0.80 的时间为 '+mark(row['floor_first_box_ge_080_t'])+
                     '，首次存在原生目标点云为 '+mark(row['floor_first_cloud_t'])+'。终局为 '+
                     str(end['reason'])+'，距合法目标点 '+format(end['distance_to_goal'],'.3f')+' m。')
        lines.append('')
        seen = set()
        for t,r in log.items():
            if abs(r['z']-obs.HEIGHT)>obs.HEIGHT_TOL:
                continue
            matches = [c for c in r['candidates'] if obs.near(c['xy'])]
            flag = ('入选' if obs.near(r['selected']) else '在候选中') if matches else None
            if flag is None or flag in seen:
                continue
            seen.add(flag)
            c = min(matches,key=lambda p:math.dist(p['xy'],obs.E_XY))
            j = next(i for i,p in enumerate(r['sa'],1) if same(p,c['xy']))
            score = 'adjusted' if a in 'BD' else 'raw'
            lines += [f"- {mark(t)} 首次{flag}。E 附近前沿原始收益 {c['raw']:.3f}，相关度 {c['relevance']:.3f}，送入排序的收益 {c[score]:.3f}，排序第 {j}，决策记录为 {r['reason']}。"]
        lines += ['']
    lines += ['本次只有一个诊断回合和一个固定随机种子。结果不能估计整体验证集的提升。','',
              '实验目录 `'+str(root)+'`。策略提交 `'+POLICY+'`。']
    (out/(token+'.json')).write_text(json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False))
    (out/(token+'.md')).write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('root',type=Path)
    arg.add_argument('output',type=Path)
    arg.add_argument('--follow',action='store_true')
    args = arg.parse_args()
    root, out = args.root.resolve(),args.output.resolve()
    plan = obs.read(root/'plan.json')
    check(plan['commit']==POLICY and plan['rows'][0]['episode_uid']==obs.UID and
          len(plan['rows'])==1 and plan['budget']==500 and plan['seed']==100,'wrong trial')
    out.mkdir()
    revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    (out/'receipt.json').write_text(json.dumps(dict(pid=os.getpid(), analysis_commit=revision,
        source=str(root),plan=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest())))
    last = None
    while True:
        pr = obs.read(root/'progress.json')
        accepted = pr['accepted']
        token = str(len(accepted))+'-'+pr['stage']
        if last != len(accepted) or pr['stage'] in ('complete','check_required'):
            report(root,token,accepted,out)
            print(time.ctime(),token,accepted,flush=True)
            last = len(accepted)
        if pr['stage'] in ('complete','check_required') or not args.follow:
            break
        if not (Path('/proc')/str(pr['pid'])).is_dir():
            raise RuntimeError('worker supervisor no longer exists')
        time.sleep(60)


if __name__ == '__main__':
    main()
