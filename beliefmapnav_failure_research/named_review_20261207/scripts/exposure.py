"""Population and matched sensitivity checks using movement commands, before viewing images."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path


def lines(path):
    with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as stream:
        yield from map(json.loads,stream)


def main():
    p=argparse.ArgumentParser()
    for key in ["root","scan","out"]:p.add_argument(key,type=Path)
    a=p.parse_args()
    geom={r['episode_uid']:r for r in lines(a.root/'diagnostics/full_opportunities_01/episodes.jsonl')}
    named=json.loads((a.scan/'episodes.json').read_text())
    matches=json.loads((a.scan/'cohort.json').read_text())['matches']
    out={}; panels={}
    for r in lines(a.root/'diagnostics/module_events_02/timeline.jsonl.gz'):
        u=r['episode_uid']; g=geom[u]; pitch=0; stretch=0; start=0; maxrange=None; runs=[]
        stair=0; changes=0
        for t,row in enumerate(r['rows']):
            if pitch:
                if stretch==0:start=t
                stretch+=1
                if maxrange is None or stretch>maxrange[1]-maxrange[0]+1:maxrange=[start,t]
            elif stretch:
                runs.append([start,t-1]);stretch=0
            if 'stair' in row['mode']:stair+=1
            if t and {row['action'],r['rows'][t-1]['action']}=={2,3}:changes+=1
            pitch+=(row['action']==4)-(row['action']==5)
        if stretch:runs.append([start,t])
        longest=(maxrange[1]-maxrange[0]+1) if maxrange else 0
        flags={'tilted_at_least_100':longest>=100,'stairs_at_least_100_and_height_span_lt_025':stair>=100 and g['height_range_m']<.25,
               'immediate_turn_reversals_at_least_40':changes>=40}
        out[u]=dict(flags=flags,success=g['success'],scene=g['scene_id'],goal=g['target_category'])
        if u in named:panels[u]=dict(tilted_ranges=runs,longest=maxrange,relative_final_tilt_commands=pitch,stair_steps=stair)
    def counts(rows):
        return dict(n=len(rows),**{k:sum(row['flags'][k] for row in rows) for k in next(iter(out.values()))['flags']})
    db={label:counts([row for row in out.values() if row['success']==s]) for s,label in [(1,'success'),(0,'failure')]}
    db['selected']=counts([out[u] for u in named])
    db['matched_failure']=counts([out[u] for u in matches]);db['matched_success']=counts([out[q['uid']] for q in matches.values()])
    b=[r for r in out.values() if r['scene']=='bxsVRursffK' and r['goal']=='chair']
    with a.out.open('x') as f:json.dump(dict(exposures=db,detail=panels,bxs_chair_full=dict(n=len(b),success=sum(r['success'] for r in b))),f,indent=1)


if __name__=='__main__':main()
