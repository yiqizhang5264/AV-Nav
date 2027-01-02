"""Cost of following existing 25 cm / 30 degree lattice bends and facing a view.

Offline shadow decisions only. No Habitat, inference, rejected-view rescue labels,
or changes to running code. Evaluate frozen candidate plans BEFORE reading outcomes.
"""
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from ch4_night_floor import ROOT, read, digest

PAIR = ROOT / 'ch4_p1pairs_20261231a'
DELTA = ROOT / 'ch4_night_delta_20270102a'
POLICY = 'a2c31a141daf7e82b8d304ef2b399053220cc720'


def turn_count(a, b):
    return round(abs((a-b+180) % 360-180)/30)


def cost(obs, bends, shot):
    """Return the cost of the feasible plan, not its risk-weighted search cost."""
    a = obs['xy']
    yaw = obs['yaw']
    moves = turns = 0
    if not bends:
        raise ValueError('no lattice path')
    for b in bends:
        d = math.dist(a, b)
        if d < 1e-5:
            continue
        count = round(d/.25)
        heading = math.degrees(math.atan2(b[1]-a[1], b[0]-a[0]))
        snapped = 30 * round(heading/30)
        # Lattice nodes are rounded to six decimals after each move.
        if count == 0 or abs(count*.25-d) > .0002 or abs(snapped-heading) > .05:
            raise ValueError('non-lattice waypoint')
        moves += count
        turns += turn_count(yaw, snapped)
        yaw, a = snapped, b
    turns += turn_count(yaw, shot['yaw'])
    pitch = round(abs(shot['pitch']-obs['pitch'])/30)
    net = turn_count(obs['yaw'], shot['yaw'])
    return dict(forward=moves, turns=turns, tilt=pitch, net_yaw=net,
                direct=moves+net+pitch, planned=moves+turns+pitch)


def keep(score, actions):
    """Same gain, reserve and opportunity price as P1, changing only cost."""
    affordable = actions + score['reserve'] <= score['remaining']
    return affordable and score['gain'] - actions/max(1,score['price']) > 0


def score_before(events, idx):
    route = events[idx]
    t = route['t']
    def last(tag):
        return next((x for x in reversed(events[:idx]) if x['t'] == t and x['event']==tag),None)
    proposal, order, obs = last('proposal'), last('station_order'), last('obs')
    if not proposal or not proposal['repair'] or not order or not obs:
        return 'not_initial_repair_route'
    if not route['points']:
        return 'no_path'
    decision = last('p1_decision')
    slot = order['queue'][0]
    if not proposal['plan'] or slot not in proposal['report'].get('shots',{}):
        return 'missing_shot'
    goal = proposal['plan']['goals']['ABC'.index(slot)]['xy']
    if math.dist(goal,route['goal']) > 1e-5:
        return 'different_goal'
    if any(x['event']=='override' and x['t']==t for x in events[:idx]):
        return 'after_action'
    try:
        pred = cost(obs,route['points'],proposal['report']['shots'][slot])
    except ValueError:
        return 'invalid_path'
    if decision:
        if decision['selected'] != slot:
            return 'different_station'
        s = decision['scores'][slot]
        assert keep(s,s['cost'])
        pred.update(decision=decision['decision'], reason=decision['reason'], p1=s['cost'],
                    proceed=keep(s,pred['planned']))
    return dict(t=t,slot=slot,track=proposal['track'],rid=proposal['rid'],**pred)


def outcome(events, idx, pred):
    actions = Counter()
    for x in events[idx+1:]:
        if x['event']=='override':
            actions[x['action']] += 1
        if x['event'] in ('exposure','return_to_native','station_failure','round',
                          'route','trigger','review','p1_decision'):
            n = x['t']-pred['t']
            if n <= 0 or n != sum(actions.values()):
                return 'no_contiguous_trip'
            if x['event']=='exposure' and x['slot']!=pred['slot']:
                return 'other_exposure'
            return dict(actual=n, actual_turn=actions[2]+actions[3],
                        actual_forward=actions[1], actual_tilt=actions[4]+actions[5],
                        end=x['event'], passed=bool(x['event']=='exposure' and
                            x['check']['valid'] and x['projected']))
    return 'censored'


def evaluate(uid, run, arm, success):
    assert read(run/'identity.json')['scene'] == uid.split(':')[0]
    q = read(run/'outcome.json')
    assert q['identity']==uid and int(q['metrics']['success'])==success
    raw=(run/'active/events.jsonl').read_bytes()
    events=[json.loads(v) for v in raw.splitlines() if v.strip()]
    rejected = Counter()
    records=[]
    for i,x in enumerate(events):
        if x['event']!='route' or x['phase']!='trip':
            continue
        pred=score_before(events,i)
        if isinstance(pred,str):
            rejected[pred]+=1
            continue
        if arm=='B' and 'decision' not in pred:
            rejected['no_p1_score']+=1
            continue
        target=outcome(events,i,pred)
        if isinstance(target,str):
            rejected[target]+=1
            continue
        records.append(dict(uid=uid,arm=arm,success=success,**pred,**target))
    return dict(uid=uid,arm=arm,path=str(run),success=success,event_sha=digest(raw),
                commit=read(run/'launch.json')['commit'],skipped=dict(rejected),
                selected=sum(1 for x in events if x['event']=='p1_decision' and x['selected']),
                records=records)


def summary(rows):
    if not rows:
        return dict(n=0)
    def mae(key):
        return statistics.mean(abs(x['actual']-x[key]) for x in rows)
    stats=dict(n=len(rows),uids=len(set(x['uid'] for x in rows)),passed=sum(x['passed'] for x in rows),
               actual=sum(x['actual'] for x in rows),turns=sum(x['actual_turn'] for x in rows),
               direct_mae=mae('direct'),planned_mae=mae('planned'))
    if all('p1' in x for x in rows):
        withheld=[x for x in rows if not x['proceed']]
        stats.update(p1_mae=mae('p1'),changed=len(withheld),changed_passed=sum(x['passed'] for x in withheld))
    return stats


def run(dst, through, n_pairs):
    assert dst.parent==ROOT and dst.name.startswith('ch4_retry_turn_') and os.nice(0)>=15
    assert read(PAIR/'plan.json')['commit']==POLICY
    pairs=list(csv.DictReader(io.StringIO((PAIR/'pairs.csv').read_text(encoding='utf-8-sig'))))[:n_pairs]
    seen={x['uid'] for x in pairs}
    assert len(seen)==n_pairs
    queue=[(x['uid'],Path(x['path_'+arm]),arm,int(x[arm])) for x in pairs for arm in 'AB']
    for k in range(1713,through+1):
        item=read(DELTA/f'{k:04d}.json')
        b=item['outcome']
        assert b['uid']==item['uid']
        if b['uid'] not in seen and item['cues']['bad_views']:
            queue.append((b['uid'],Path(b['run']),'delta',b['success']))
    rows=[]
    for args in queue:
        rows.append(evaluate(*args))
        time.sleep(.04)
    flat=[x for q in rows for x in q['records']]
    stats={arm:summary([x for x in flat if x['arm']==arm]) for arm in ('A','B','delta')}
    c=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    result=dict(commit=c,policy=POLICY,through=through,pairs=n_pairs,summaries=stats,episodes=rows)
    dst.mkdir()
    with (dst/'audit.json').open('x') as out:
        json.dump(result,out,allow_nan=False,indent=1)
    print(stats)


if __name__ == '__main__':
    import sys
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),int(sys.argv[3]))
