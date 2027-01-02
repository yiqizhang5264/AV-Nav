"""Aggregate frozen offline decisions. No episode summation past the first fork."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import statistics
import hashlib
import random
from ch4_night_floor import read
from ch4_p0value import POLICIES


def pct(n,d):
    return round(100*n/d,3) if d else None


def auc(pairs):
    # Probability of ranking a sampled positive above a negative. Ties get 1/2.
    bins={}
    for score,y in pairs:
        bins.setdefault(score,[0,0])[int(y)]+=1
    n0=n1=0
    total=0
    for s in sorted(bins):
        neg,pos=bins[s]
        total+=pos*(n0+.5*neg)
        n0+=neg
        n1+=pos
    return round(total/(n0*n1),4) if n0*n1 else None


def repairs(rows):
    return [(r,d) for r in rows for d in r['items'] if d['stage']=='repair']


def check_rows(rows):
    assert len({r['uid']for r in rows})==len(rows)
    for r in rows:
        assert sum(r['skip'].values())+len(r['items'])==r['nroute']
        for key in POLICIES:
            assert r['cuts'][key]==next((i for i,d in enumerate(r['items']) if d['defer'][key]),None)
        for d in r['items']:
            y=d['label']
            assert not y['strict'] or (y['plain'] and y['actions'] and not y['reviews'] and not y['nframes'])
            assert 0<=d['gain']<=1.0000001


def selected(rows,policy):
    return [(r,r['items'][r['cuts'][policy]]) for r in rows if r['cuts'][policy] is not None]


def summarize(rows,policy):
    c=selected(rows,policy)
    y=[d['label'] for r,d in c]
    st=[k for k in y if k['strict']]
    def count(k):
        return sum(bool(w[k]) for w in y)
    return dict(cut=len(c),strict=len(st),plain=count('plain'),
                strict_steps=sum(k['actions']for k in st),
                strict_failed_shots=sum(k['failed_shots']for k in st),
                plain_steps=sum(k['actions'] for k in y if k['plain']),
                plain_failed_shots=sum(k['failed_shots']for k in y if k['plain']),
                strict_mean=round(statistics.mean(k['actions'] for k in st),2) if st else None,
                strict_median=statistics.median(k['actions']for k in st) if st else None,
                touched_success=sum(r['success'] for r,d in c),
                touched_restored=sum(r['success'] and not r['base'] for r,d in c),
                touched_regressed=sum(r['base'] and not r['success'] for r,d in c),
                strict_regressed=sum(d['label']['strict'] and r['base'] and not r['success'] for r,d in c),
                strict_success=sum(r['success'] and d['label']['strict'] for r,d in c),
                strict_budget_regressed=sum(d['label']['strict'] and r['base'] and not r['success'] and r['stop']=='budget' for r,d in c),
                same_stop=count('stop'),with_good=count('nframes'),with_sent=count('nsent'),
                sent_success=sum(bool(d['label']['nsent'])and r['success'] for r,d in c),
                good_success=sum(bool(d['label']['nframes'])and r['success'] for r,d in c),
                stop_success=sum(d['label']['stop']and r['success'] for r,d in c),
                stop_restored=sum(d['label']['stop']and r['success']and not r['base']for r,d in c),
                any_positive=count('positive'),any_negative=count('negative'),any_write=count('writes'),
                any_native=count('native'),any_rejection=count('rejection'),any_axis=count('axis'),
                next_good=count('next_good'),n_exposure=sum(w['next_event']=='exposure' for w in y),
                other_unknown=sum(not (w['released'] or w['stop']) for w in y),
                exit=Counter(w['exit']for w in y),cause=Counter(d['cause'] for r,d in c))


def scorecard(rows):
    attempts=repairs(rows)
    all_next=[d for r,d in attempts if d['label']['next_event']=='exposure']
    sections=[d for r,d in attempts if d['label']['actual'] is not None]
    def error(k):
        return round(statistics.mean(abs(d['label']['actual']-d[k])for d in sections),4)if sections else None
    def rank(ds):
        return {k:auc([(d[k],d['label']['next_good']) for d in ds])for k in ['gain','novelty','gain_per_step','last_gain','planned']}
    return dict(n=len(rows),success=sum(r['success']for r in rows),
                recovered=sum(r['success'] and not r['base'] for r in rows),
                regressed=sum(r['base'] and not r['success']for r in rows),
                by_version=Counter(r['version'][:7]for r in rows),scenes=len(set(r['scene']for r in rows)),
                trigger_episodes=sum(bool(r['ntrigger'])for r in rows),
                repairs_total=sum(r['nrepair']for r in rows),routes=sum(r['nroute']for r in rows),
                n_first=sum(d['stage']=='first'for r in rows for d in r['items']),
                skips=sum((Counter(r['skip'])for r in rows),Counter()),
                n_scored=len(attempts),n_eligible=sum(d['protect']=='none' for r,d in attempts),
                n_retry_uid=len({r['uid']for r,d in attempts}),
                n_retry_scene=len({r['scene'] for r,d in attempts}),
                n_strict_uid=len({r['uid'] for r,d in attempts if d['label']['strict']}),
                n_strict_activations=len({(r['uid'],d['activation'])for r,d in attempts if d['label']['strict']}),
                n_plain_uid=len({r['uid']for r,d in attempts if d['label']['plain']}),
                n_attempt_uid=len({r['uid']for r,d in attempts if d['protect']=='none'}),
                n_eligible_strict_uid=len({r['uid']for r,d in attempts if d['protect']=='none' and d['label']['strict']}),
                n_retry_success=len({r['uid']for r,d in attempts if r['success']}),
                n_successful_stop_at_risk=len({r['uid']for r,d in attempts if d['label']['stop'] and r['success']}),
                n_usable=len(all_next),n_good=sum(d['label']['next_good']for d in all_next),
                n_available=len(sections),mae_net=error('direct'),mae_path=error('planned'),
                protection=Counter(d['protect'] for r,d in attempts),
                auc_next=rank(all_next),
                auc_first_next=rank([d for r,d in attempts if r['items'].index(d)==next(i for i,w in enumerate(r['items'])if w['stage']=='repair') and d['label']['next_event']=='exposure']),
                rules={p:summarize(rows,p)for p in POLICIES})


def bootstrap(rows):
    # Cluster by scene for descriptive uncertainty on affected outcomes only.
    clusters=[]
    for scene in sorted(set(r['scene'] for r in rows)):
        rs=[r for r in rows if r['scene']==scene]
        z=summarize(rs,'protected')
        clusters.append((z['cut'],z['strict'],z['touched_success'],
                         sum(r['success']for r in rs),z['strict_steps'],len(rs)))
    rng=random.Random(20270102)
    out=[[],[],[]]
    for _ in range(2000):
        a,b,c,d,e,f=map(sum,zip(*rng.choices(clusters,k=len(clusters))))
        for i,(num,den) in enumerate(((b,a),(c,d),(e,f))):
            if den:out[i].append(num/den)
    return {k:[round(sorted(s)[int(q*(len(s)-1))],5)for q in (.025,.975)]if s else []
            for k,s in zip(('strict_per_cut','touched_per_success','strict_steps_per_episode'),out)}


def main(src,dst):
    cfg=read(src/'settings.json')
    n=read(src/'done.json')['count']
    assert n==cfg['count']
    rows=[read(src/f'{i:04d}.json')for i in range(1,n+1)]
    check_rows(rows)
    dst.mkdir()
    res=dict(cohort=cfg,overall=scorecard(rows),
             latest=scorecard([x for x in rows if x['version'].startswith('2b2a8c5')]),
             by_version={v:summarize([r for r in rows if r['version'][:7]==v],'protected')
                for v in sorted({r['version'][:7]for r in rows})},
             bounds=bootstrap(rows))
    with (dst/'summary.json').open('x') as out:
        json.dump(res,out,indent=1,allow_nan=False)
    with (dst/'first_forks.csv').open('x',encoding='utf-8-sig',newline='') as out:
        w=None
        for p in POLICIES:
            for r,d in selected(rows,p):
                x=dict(policy=p,**{k:r[k] for k in ('uid','order','category','version','base','success','spl','stop','steps','path','event_sha')},
                       **{k:v for k,v in d.items()if k not in ('defer','label')},**{'out_'+k:v for k,v in d['label'].items()})
                if w is None:
                    w=csv.DictWriter(out,fieldnames=list(x));w.writeheader()
                w.writerow(x)
    print(json.dumps(res['overall']['rules']['protected']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('src',type=Path)
    parser.add_argument('dst',type=Path)
    args=parser.parse_args()
    main(args.src,args.dst)
