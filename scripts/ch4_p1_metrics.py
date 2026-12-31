"""Audit completed P1 reset pairs. Historical outcomes only define the cohorts."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def trace(record):
    path = Path(record['path'])
    prefix = lines(path/'prefix.jsonl')
    events = lines(path/'active/events.jsonl')
    actions = [r['action'] for r in prefix]
    n = record['steps']
    require(0 < n <= 500 and len(actions) == n and (actions[-1] == 0 or n == 500)
            and 0 not in actions[:-1] and hashlib.sha256(bytes(actions)).hexdigest() == record['action_sha256'],
            'incomplete terminal actions')
    require([r['t'] for r in prefix] == [e['t'] for e in events if e['event'] == 'obs'] == list(range(n)),
            'incomplete observation sequence')
    return prefix, events


def alignment(a, b, left, right):
    """The current observation precedes the action and belongs to the matched prefix."""
    fork = next((i for i,(p,q) in enumerate(zip(a,b)) if p['action'] != q['action']), None)
    if fork is None and len(a) != len(b):
        fork = min(len(a),len(b))
    require(not any(e['event']=='p1_decision' for e in left), 'P1 active in control')
    decisions = [(j,e) for j,e in enumerate(right) if e['event']=='p1_decision']
    require(all(0 <= e['t'] < len(b) and e['decision'] and e['reason'] for _,e in decisions),
            'invalid P1 decision')
    acted = [(j,e) for j,e in decisions if e['decision']!='retry']
    # Preserve execution order, including distinct interventions at the same t.
    first = acted[0][1]['t'] if acted else None
    early = first is not None and fork is not None and fork < first
    aligned = False
    if first is not None and not early and first < min(len(a),len(b)):
        def evidence(events):
            # A may have already continued the original policy at t. Compare only
            # measurements and semantic evidence available to B before intervention.
            fields = {'obs':('xy','yaw','pitch','floor','boxes','native_cloud'),
                      'review_yolo':('ran','boxes'), 'semantic_request':('request_sha',),
                      'review':('verdict','result')}
            return [(e['t'],e['event'],[e.get(k) for k in fields[e['event']]])
                    for e in events if e['event'] in fields and e['t'] <= first]
        old = evidence(left)
        new = evidence(right[:acted[0][0]])
        aligned = (any(t==first and kind=='obs' for t,kind,_ in new)
                   and old[:len(new)] == new
                   and all(a[i]['pre']==b[i]['pre'] and a[i]['gps']==b[i]['gps']
                           for i in range(first+1)))
    return dict(first_fork=fork, first_intervention=first, aligned_intervention=aligned,
                fork_before_intervention=early, fork_without_intervention=first is None and fork is not None,
                fork_at_intervention=aligned and fork == first,
                p1_decisions=len(decisions), p1_retries=len(decisions)-len(acted),
                intervention_t=[e['t'] for _,e in acted], intervention_kind=[e['decision'] for _,e in acted],
                intervention_reason=[e['reason'] for _,e in acted])


def compare(a,b):
    require(a['arm']=='A' and b['arm']=='B' and a['uid']==b['uid'] and a['gpu']==b['gpu'], 'pair mismatch')
    group = a['history']
    require(group in ('10','01') and group==b['history'] and
            all(r['main_success']==r['old']==int(group[1]) for r in (a,b)), 'wrong history')
    require(a['category']==b['category'] and a['hook']=='ch4_early_live:install'
            and b['hook']=='ch4_p1:install', 'wrong target or hook')
    paths = [Path(x['path']) for x in (a,b)]
    require(json.loads((paths[0]/'identity.json').read_bytes())==
            json.loads((paths[1]/'identity.json').read_bytes()), 'pair identity mismatch')
    pa,ea = trace(a)
    pb,eb = trace(b)
    return dict(uid=a['uid'],group=group,history=int(group[1]),main=a['main_success'],
                target=a['category'],gpu=a['gpu'],A=int(a['success']),B=int(b['success']),
                steps_A=a['steps'],steps_B=b['steps'],saved=a['steps']-b['steps'],
                spl_A=a['spl'],spl_B=b['spl'],spl_pp=100*(b['spl']-a['spl']),
                path_saved_m=a['travel_m']-b['travel_m'],overrides_saved=a['overrides']-b['overrides'],
                review_delta=b['reviews']-a['reviews'],call_delta=b['qwen_calls']-a['qwen_calls'],
                reason_A=a['reason'],reason_B=b['reason'],stop_A=a['stop_source'],stop_B=b['stop_source'],
                secs_A=a['seconds'],secs_B=b['seconds'],historical_A_equal=a['old_actions_equal'],
                p0_exit_A=a['exit_t'],p0_exit_B=b['exit_t'],
                path_A=a['path'],path_B=b['path'],**alignment(pa,pb,ea,eb))


def summary(rows):
    n = len(rows)
    counts = Counter((r['A'],r['B']) for r in rows)
    stats = dict(n=n,rescued=counts[0,1],lost=counts[1,0],net=counts[0,1]-counts[1,0],
                 both_success=counts[1,1],both_failure=counts[0,0],
                 success_A=sum(r['A'] for r in rows),success_B=sum(r['B'] for r in rows),
                 history_success=sum(r['history'] for r in rows),
                 history_to_failure=sum(r['history']==1 and not r['B'] for r in rows),
                 historical_gains=sum(r['history']==0 and r['B']==1 for r in rows),
                 historical_A_changed=sum(r['history']!=r['A'] for r in rows),
                 triggered_B=sum(r['first_intervention'] is not None for r in rows),
                 interventions=sum(len(r['intervention_t']) for r in rows),
                 aligned_interventions=sum(r['aligned_intervention'] for r in rows),
                 forks_before_intervention=sum(r['fork_before_intervention'] for r in rows),
                 forks_at_intervention=sum(r['fork_at_intervention'] for r in rows),
                 forks_without_intervention=sum(r['fork_without_intervention'] for r in rows),
                 saved_total=sum(r['saved'] for r in rows))
    if n:
        for k in ('steps_A','steps_B','saved','spl_A','spl_B','spl_pp','path_saved_m',
                  'overrides_saved','call_delta','review_delta','secs_A','secs_B'):
            stats[k] = math.fsum(r[k] for r in rows)/n
        stats['sr_pp'] = 100*stats['net']/n
    return stats


def strata(rows):
    require(len({r['uid'] for r in rows})==len(rows),'duplicated pair')
    out = {k:summary([r for r in rows if fn(r)]) for k,fn in [
        ('overall',lambda r: True), ('loss31',lambda r: r['group']=='10'),
        ('gain32',lambda r: r['group']=='01'), ('triggered',lambda r: r['first_intervention'] is not None),
        ('aligned',lambda r: r['aligned_intervention']),('at_fork',lambda r: r['fork_at_intervention']),
        ('no_trigger',lambda r: r['first_intervention'] is None),
        ('both_success',lambda r: r['A']==r['B']==1)]}
    return dict(out,historical_success=out['gain32'],historical_failure=out['loss31'])


def markdown(state,rows):
    out = ['# P1 自适应重试配对评估','',
           'A 和 B 均启用 P0。B 额外启用视点自适应重试。每组从同一出生位姿重启两次，均通过自然终局核验后计入。',
           '历史退化组来自原成功后超时的 31 集，历史恢复组来自原失败后成功的 32 集。定向样本不能代表完整验证集。',
           '挽救指 A 失败、B 成功。退化指 A 成功、B 失败。步数节省按 A 减 B，SPL 变化按 B 减 A 计算，含失败与未干预回合。','',
           '|分组|完成|A 成功|B 成功|挽救|退化|平均节省步数|SPL 变化（百分点）|干预回合|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,label in [('overall','全部'),('loss31','历史退化'),('gain32','历史恢复'),
                       ('both_success','两臂均成功'),('triggered','有干预'),('aligned','干预前一致'),
                       ('at_fork','首次干预当步分歧且此前一致'),('no_trigger','无干预')]:
        v = state[name]
        if v['n']:
            out.append(('|'+label+'|{n}|{success_A}|{success_B}|{rescued}|{lost}|{saved:.2f}|{spl_pp:+.2f}|{triggered_B}|').format(**v))
    if not rows:
        out.append('尚无已核验的完整配对。')
    for key,note in [('loss31','历史退化组已配对 {n} 集，B 成功 {historical_gains} 集，其中 A 失败、B 成功 {rescued} 集。'),
                     ('gain32','历史恢复组已配对 {n} 集，B 失败 {history_to_failure} 集，其中 A 成功、B 失败 {lost} 集。')]:
        if state[key]['n']:
            out.extend(['',note.format(**state[key])])
    out += ['', '首次干预前动作已分歧 {forks_before_intervention} 组，无干预但动作分歧 {forks_without_intervention} 组。'.format(**state['overall']),
            '选择沿用重试时只记录决策。干预前一致要求此前动作一致，且干预时及之前的位姿、观测和已有语义证据一致。分组可重叠。','',
            '|回合|历史|A→B|步数 A→B|节省|SPL 变化（百分点）|首次干预|首次动作分歧|干预前一致|',
            '|---|---|---|---|---:|---:|---:|---:|---|']
    for x in rows:
        t = x['first_intervention']
        fork = x['first_fork']
        out.append('|{uid}|{group}|{A}→{B}|{steps_A}→{steps_B}|{saved}|{spl_pp:+.2f}|'.format(**x)
                   +f"{t if t is not None else '无'}|{fork if fork is not None else '无'}|"
                   +('—' if t is None else '是' if x['aligned_intervention'] else '否')+'|')
    return '\n'.join(out)+'\n'
