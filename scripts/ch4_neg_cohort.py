"""Frozen search for repeated *active* negative verification followed by a real action."""
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path

CUT = 1798648294
ANCHOR = 'q3zU7Yy5E5s:53'
C = collections.Counter


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def lines(f):
    return [json.loads(x) for x in f.read_bytes().splitlines() if x.strip()]


def records(runs):
    main = runs/'ch4_hm3dv1_name_20261228a'
    primary = (read(main/'boundary_prior.json') +
               [read(f) for f in sorted(main.glob('retained_verified_*.json'))] +
               lines(main/'results.jsonl')[:434])
    assert len(primary) == len({r['uid'] for r in primary}) == 1409
    assert primary[-1]['uid'] == 'zt1RVoi7PcG:69'
    aux = []
    for name in ('ch4_name39_20261227a','ch4_guard92_861a8f8_20261226a',
                 'ch4_pitch92_a8b3820_20261224a','ch4_hm3dv1_guard_20261225a'):
        aux.extend(lines(runs/name/'results.jsonl'))
    for name in ('ch4_assoc20_20261229a','ch4_init30_20261228a','ch4_revoke50_20261229a',
                 'ch4_revoke53_20261230c','ch4_bind53_20261230a','ch4_conflict53_20261230a'):
        for f in sorted((runs/name).glob('episodes/*/*/attempt_*/verified.json')):
            if f.stat().st_mtime <= CUT:
                aux.append(read(f))
    seen = set()
    for scope, items in [('main',primary),('supplement',aux)]:
        for r in items:
            path = r['path']
            if path not in seen:
                yield scope,r
                seen.add(path)


def screen(events):
    # Never join reviews across policies, episodes, floors or an intervening positive.
    current, requests, serial = None, [], 0
    for j,e in enumerate(events):
        tag = e['event']
        if tag == 'obs' and current != e['floor']:
            current = e['floor']
            serial += 1
        elif tag == 'review_request':
            req,linked = e,False
        elif tag == 'association':
            linked = e['evidence'].get('status') == 'linked'
        elif tag == 'review':
            assert req['t'] == e['t'] and linked
            requests.append((j,serial,req,e['verdict']))
    seen = collections.defaultdict(list)
    pairs = []
    for j,serial,q,verdict in requests:
        tr = q['track']
        prior = seen[serial,tr]
        if verdict != 'negative':
            if verdict == 'positive':
                prior.clear()
            continue
        after = []
        for e in events[j+1:]:
            if e['event'] in ('review_request','return_to_native','override','trigger'):
                break
            after.append(e)
        prefix = any(e['event']=='early_deferred' and e['reason']=='semantic_negative'
                     and e['track']==tr and e['remaining'] for e in after)
        if not prefix:
            prior.clear()
            continue
        for prev in prior:
            a,b = prev['views'],q['views']
            distinct = all({x[k] for x in a}.isdisjoint({x[k] for x in b})
                           for k in ('t','rgb_sha256'))
            dist = min(math.dist(x['pose'][:2],y['pose'][:2]) for x,y in itertools.product(a,b))
            floor = current_floor(events,j)
            actions,again = [],[]
            active = True
            for r in events[j+1:]:
                if r['event']=='obs' and r['floor']!=floor:
                    break
                if r['event']=='return_to_native':
                    active = False
                if r['event']=='trigger':
                    active = r['track']==tr
                    if active:
                        again.append(r['t'])
                if active and r['event']=='override' and r['phase'] in ('trip','repair','plan'):
                    actions.append(r['t'])
            if not actions:
                continue
            tier = 'independent' if distinct and dist>=.25-1e-5 else 'near' if distinct else 'shared'
            pairs.append(dict(track=tr,t1=prev['t'],t2=q['t'],photos=[[x['t'] for x in l] for l in (a,b)],
                              baseline_m=dist,tier=tier,follow_up=len(actions),first=actions[0],
                              later_triggers=again))
        prior.append(q)
    return pairs


def current_floor(es,j):
    return next(x['floor'] for x in reversed(es[:j]) if x['event']=='obs')


def discover(runs):
    index = []
    by_uid = collections.defaultdict(list)
    for scope,r in records(runs):
        uid = r['uid']
        info = dict(uid=uid,scope=scope,success=int(r['success']),steps=r['steps'],spl=r['spl'],
                    path=r['path'],hook=r['hook'],actions=r['action_sha256'],reviews=r['reviews'])
        index.append(info)
        if r['reviews']<2:
            continue
        d = Path(r['path'])
        raw = (d/'active/events.jsonl').read_bytes()
        ev = [json.loads(q) for q in raw.splitlines() if q.strip()]
        assert sum(e['event']=='review' for e in ev)==r['reviews']
        info.update(log_sha=digest(raw),pairs=screen(ev))
        if info['pairs']:
            by_uid[uid].append(info)
    tiers = ['independent','near','shared']
    def rank(info):
        return min(tiers.index(x['tier']) for x in info['pairs'])
    chosen = []
    for uid,hits in by_uid.items():
        # Choose by geometry then primary before supplementary. Never sort hits by outcome.
        evidence = min(hits,key=lambda x:(rank(x),x['scope']!='main',x['path']))
        main = next((i for i in index if i['uid']==uid and i['scope']=='main'),None)
        chosen.append(dict(evidence,tier=tiers[rank(evidence)],main_success=main['success'] if main else None,
                           n_hits=len(hits),anchor=uid==ANCHOR))
    return index,chosen


if __name__=='__main__':
    index,chosen=discover(Path('/home/zyq/AV-Nav/runs'))
    print('sources',C(i['scope']for i in index),'multi',C(i['scope']for i in index if i['reviews']>=2))
    print('digest',digest(json.dumps(index,sort_keys=True).encode()))
    print(C((r['tier'],r['success']) for r in chosen if not r['anchor']))
    for r in sorted(chosen,key=lambda r:r['tier']):
        print(r['uid'],r['tier'],r['scope'],r['success'],r['main_success'],r['steps'],r['n_hits'])
