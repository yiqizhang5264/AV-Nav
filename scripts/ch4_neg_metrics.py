"""Analyze only verified terminal pairs. Keep the source-history and A/B contrasts separate."""
from collections import Counter
import math


def compare(a,b):
    assert a['arm']=='A' and b['arm']=='B' and a['uid']==b['uid'] and a['gpu']==b['gpu']
    assert a['tier']==b['tier'] and a['old']==b['old']
    return dict(uid=a['uid'],tier=a['tier'],scope=a['scope'],target=a['category'],gpu=a['gpu'],
                history=a['old'],main=a['main_success'],A=int(a['success']),B=int(b['success']),
                steps_A=a['steps'],steps_B=b['steps'],saved=a['steps']-b['steps'],
                spl_A=a['spl'],spl_B=b['spl'],spl_pp=100*(b['spl']-a['spl']),
                path_saved_m=a['travel_m']-b['travel_m'],
                overrides_saved=a['overrides']-b['overrides'],
                review_delta=b['reviews']-a['reviews'],call_delta=b['qwen_calls']-a['qwen_calls'],
                reason_A=a['reason'],reason_B=b['reason'],stop_A=a['stop_source'],stop_B=b['stop_source'],
                secs_A=a['seconds'],secs_B=b['seconds'],control_repeated=bool(a['repeated']),
                historical_A_equal=a['old_actions_equal'],exit_t=b['exit_t'],exit_tracks=b['exit_tracks'],
                new_skips=b['skip_t'],proofs=b['proofs'],path_A=a['path'],path_B=b['path'])


def summary(items):
    n=len(items)
    match=Counter((r['A'],r['B']) for r in items)
    out=dict(n=n,rescued=match[0,1],lost=match[1,0],net=match[0,1]-match[1,0],
             both_success=match[1,1],both_failure=match[0,0],
             repeated_A=sum(r['control_repeated'] for r in items),
             exited_B=sum(bool(r['exit_t']) for r in items),
             aligned_exits=sum(r['aligned_exit'] for r in items),
             forks_before_exit=sum(r['fork_before_exit'] for r in items),
             success_A=sum(r['A'] for r in items),success_B=sum(r['B'] for r in items),
             history_success=sum(r['history'] for r in items),
             history_to_failure=sum(r['history']==1 and not r['B'] for r in items),
             main_to_failure=sum(r['main']==1 and not r['B'] for r in items),
             historical_gains=sum(r['history']==0 and r['B']==1 for r in items))
    if n:
        for k in ('steps_A','steps_B','saved','spl_A','spl_B','spl_pp','path_saved_m',
                  'overrides_saved','call_delta','review_delta','secs_A','secs_B'):
            out[k]=math.fsum(r[k] for r in items)/n
        out['sr_pp']=100*out['net']/n
    return out


def strata(rows):
    return {k:summary([r for r in rows if fn(r)]) for k,fn in [
        ('overall',lambda x:True),('independent',lambda x:x['tier']=='independent'),
        ('near',lambda x:x['tier']=='near'),('shared',lambda x:x['tier']=='shared'),
        ('primary_source',lambda x:x['scope']=='main'),('supplement',lambda x:x['scope']!='main'),
        ('exited',lambda x:bool(x['exit_t'])),('aligned',lambda x:x['aligned_exit']),
        ('both_success',lambda x:x['A']==x['B']==1),('no_exit',lambda x:not x['exit_t']),
        ('historical_success',lambda x:x['history']==1),('historical_failure',lambda x:x['history']==0),
        ('main_success',lambda x:x['main']==1)]}


def markdown(state,rows):
    out=['# 同一候选重复判负后的提前终止配对实验','',
         'A 和 B 均从出生点运行至自然终局，沿用相同的原生确认冲突处理。B 增加关联负面证据提前终止及复看暂停。',
         '计入两臂均通过终局核验的回合。节省步数为 A 减 B，SPL 变化为 B 减 A 的百分点。包含未触发退出和失败回合。',
         '分组基于历史筛选轨迹。不同照片且拍摄间距达到一步只表示具有独立观测的可能。实际表面匹配在运行中核查。',
         '重叠分组不可相加。动作出现分歧前已存在观测差异时，不能直接归因于退出机制。','',
         '|分组|完成|A 成功|B 成功|挽救|退化|平均节省步数|SPL 变化（百分点）|触发退出|',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,label in [('overall','全部'),('independent','独立视点候选'),('near','机位接近'),('shared','复用照片'),
                       ('primary_source','主评估命中'),('supplement','专项命中'),('both_success','双成功'),
                       ('exited','实际退出'),('aligned','退出前一致'),('no_exit','未退出')]:
        v=state[name]
        if v['n']:
            out.append(('|'+label+'|{n}|{success_A}|{success_B}|{rescued}|{lost}|{saved:.2f}|{spl_pp:+.2f}|{exited_B}|').format(**v))
    out+=['','|回合|筛选结果|主评估|A→B|步数 A→B|节省|SPL 变化（百分点）|退出步|首次动作分歧|',
          '|---|---:|---:|---:|---:|---:|---:|---|---|']
    for x in rows:
        out.append('|{uid}|{history}|{main}|{A}→{B}|{steps_A}→{steps_B}|{saved}|{spl_pp:+.2f}|{exit_t}|{first_fork}|'.format(**x))
    out+=['','历史命中轨迹与 A 重新评估的结果可能不一致，挽救与退化主统计以 A 和 B 为准。历史成功转 B 失败另见 pairs.csv。']
    return '\n'.join(out)+'\n'
