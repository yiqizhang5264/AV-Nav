"""Descriptive checks at a common decision point, with no policy re-fitting.

Run against the read-only, second-pass P0 audit. Exports only small derived
records, not the source action sequences, prompts, media or machine paths.
"""
import csv
import json
from pathlib import Path
import random
import sys
from collections import Counter
from statistics import mean

from ch4_p0value_summary import read, repairs, selected, check_rows, auc


def write_csv(path, items):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(items[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(items)


def fork_row(r, d):
    y = d['label']
    return dict(order=r['order'], uid=r['uid'], category=r['category'], version=r['version'][:7],
                baseline_success=r['base'], recorded_success=r['success'], recorded_stop=r['stop'],
                terminal_steps=r['steps'], recorded_spl=round(r['spl'], 6),
                t=d['t'], route_line=d['line'], activation=d['activation'], track=d['track'],
                slot=d['slot'], cause=d['cause'], gain=round(d['gain'], 6),
                novelty=round(d['novelty'], 6), scale=round(d['scale'], 6), edge=round(d['edge'], 6),
                usable_budget=max(1,d['remaining']-d['reserve']), forward=d['forward'],
                turns=d['turns'], pitch_actions=d['tilt'], net_cost=d['direct'], route_cost=d['planned'],
                next_event=y['next_event'], next_t=y['next_t'], observed_cost=y['actual'],
                end_t=y['until'], exit=y['exit'], suffix_actions=y['actions'], failed_shots=y['failed_shots'],
                strict_empty=int(y['strict']), no_qualified_review=int(y['plain']),
                qualified=y['nframes'], sent=y['nsent'], accepted_stop=int(y['stop']),
                positive=int(y['positive']), negative=int(y['negative']), associated=y['writes'],
                native=int(y['native']), axis=int(y['axis']), detected=int(y['any_box']),
                rejection=int(y['rejection']))


def common(rows):
    # One opportunity per episode. Compare the two groups at the same ordinal,
    # rather than comparing a first cut to every retained retry.
    first = {}
    for r,d in repairs(rows):
        if d['protect']=='none':
            first.setdefault(r['uid'],(r,d))
    counts = {}
    for name, take in [('defer',True), ('keep',False)]:
        ys=[d['label'] for r,d in first.values() if d['defer']['protected']==take]
        counts[name]=dict(n=len(ys),strict=sum(y['strict'] for y in ys),
                          exposed=sum(y['next_event']=='exposure' for y in ys),
                          good=sum(y['next_good'] for y in ys),
                          useful_suffix=sum(bool(y['nframes']) for y in ys))
    cluster=[]
    for scene in sorted({r['scene'] for r,d in first.values()}):
        z=Counter((d['defer']['protected'],d['label']['strict'])
                  for r,d in first.values() if r['scene']==scene)
        cluster.append([z[True,True],z[True,False],z[False,True],z[False,False]])
    rng=random.Random(20270102)
    diff=[]
    for _ in range(2000):
        a,b,c,d=map(sum,zip(*rng.choices(cluster,k=len(cluster))))
        if a+b and c+d:
            diff.append(100*(a/(a+b)-c/(c+d)))
    counts['strict_gap_pp_scene_interval']=[round(sorted(diff)[int(q*(len(diff)-1))],3)
                                            for q in (.025,.975)]
    first_exp=[d for r,d in first.values() if d['label']['next_event']=='exposure']
    counts['first_exp_gain_auc']=auc([(d['gain'],d['label']['next_good']) for d in first_exp])
    return counts


def extra(rows):
    sel=selected(rows,'protected')
    out=dict(common=common(rows), cost={}, observed={}, split={})
    for key in ['all','exposure','other']:
        ds=[d for r,d in repairs(rows) if d['label']['actual'] is not None and
            (key=='all' or (key=='exposure')==(d['label']['next_event']=='exposure'))]
        out['cost'][key]=dict(n=len(ds),actual=round(mean(d['label']['actual'] for d in ds),4),
                              direct_mae=round(mean(abs(d['direct']-d['label']['actual']) for d in ds),4),
                              path_mae=round(mean(abs(d['planned']-d['label']['actual']) for d in ds),4),
                              within_one=sum(abs(d['planned']-d['label']['actual'])<=1 for d in ds))
    for k,sub in [('all',sel),('fail',[(r,d) for r,d in sel if not r['success']]),
                  ('success',[(r,d) for r,d in sel if r['success']]),
                  ('budget',[(r,d) for r,d in sel if r['stop']=='budget']),
                  ('regressed_budget',[(r,d) for r,d in sel if r['stop']=='budget' and r['base'] and not r['success']]),
                  ('restored',[(r,d) for r,d in sel if r['success'] and not r['base']])]:
        y=[d['label'] for r,d in sub]
        out['observed'][k]=dict(n=len(y), strict=sum(a['strict'] for a in y),
                               gross=sum(a['actions'] for a in y if a['strict']),
                               with_shot=sum(bool(a['nframes']) for a in y),
                               late_shot=sum(bool(a['nframes']) and not a['next_good'] for a in y),
                               with_sent=sum(bool(a['nsent']) for a in y), stops=sum(a['stop'] for a in y))
    for r,d in sel:
        k='{}-{}'.format(r['base'],r['success'])
        out['split'][k]=out['split'].get(k,0)+1
    return out


def run(src,dst):
    ds=[read(x) for x in sorted(src.glob('[0-9]*.json'))]
    s=read(src/'summary/summary.json')
    assert len(ds)==s['overall']['n']==read(src/'done.json')['count']
    check_rows(ds)
    s['cohort']={k:s['cohort'][k] for k in ('head','first_pass','source','reference','count','split','numpy','policies')}
    for key,group in [('overall',ds),('latest',[r for r in ds if r['version'].startswith('2b2a8c5')])]:
        s[key]['post_audit']=extra(group)
    forks=[fork_row(r,d) for r,d in selected(ds,'protected')]
    assert len(forks)==s['overall']['rules']['protected']['cut']
    dst.mkdir()
    write_csv(dst/'forks.csv',forks)
    write_csv(dst/'successful_forks.csv',[a for a in forks if a['recorded_success']])
    write_csv(dst/'rules.csv',[dict(scope=k, policy=p, **{j:v for j,v in d.items() if j not in ('exit','cause')})
                               for k in ['overall','latest'] for p,d in s[k]['rules'].items()])
    with (dst/'metrics.json').open('x') as f:
        json.dump(s,f,indent=1,allow_nan=False)
        f.write('\n')
    print(s['overall']['post_audit'])
    print(s['latest']['post_audit'])


if __name__=='__main__':
    run(*(Path(p).resolve() for p in sys.argv[1:]))
