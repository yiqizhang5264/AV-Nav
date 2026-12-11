"""Require observed spatial returns before counting repeated frontier competition."""
import argparse
import collections
import json
import math
from pathlib import Path


def loops(steps, minimum_separation=1.0):
    runs=[]; events=[]
    for s in steps:
        ring=s.get('ring');body=s.get('body')
        if s['mode']!='explore' or not body or not ring or not ring['verified']:
            runs=[];continue
        center=ring['center']
        if runs and s['policy_step']!=runs[-1]['frames'][-1]['policy_step']+1:runs=[]
        if runs and math.dist(center,runs[-1]['center'])<=7:
            runs[-1]['frames'].append(s);continue
        runs.append(dict(center=center,frames=[s]));runs=runs[-4:]
        for size in (3,4):
            if len(runs)<size:continue
            g=runs[-size:];dist=math.dist(g[0]['center'],g[1]['center'])/20
            if dist<minimum_separation or math.dist(g[0]['center'],g[2]['center'])>7:continue
            if size==4 and math.dist(g[1]['center'],g[3]['center'])>7:continue
            path=[g[0]['frames'][-1]]+[v for group in g[1:] for v in group['frames']]
            n=len(path)-1
            if n>12:continue
            acts=[v['action'] for v in path[:-1]];uv=[v['body']['uv'] for v in path];travel=sum(math.dist(a,b) for a,b in zip(uv,uv[1:]))/20
            events.append(dict(type='ABA' if size==3 else 'ABAB',start=path[0]['policy_step'],end=path[-1]['policy_step'],separation_m=dist,actions=acts,travel_m=travel,opposed_turns=2 in acts and 3 in acts,low_translation_oscillation=2 in acts and 3 in acts and travel<=.25))
    return events


def main():
    ap=argparse.ArgumentParser();ap.add_argument('windows',type=Path);ap.add_argument('out',type=Path);args=ap.parse_args();windows=[json.loads(l) for l in args.windows.read_text().splitlines()];
    with args.out.open('x') as f:
        json.dump({str(g):[dict(uid=w['uid'],success=w['success'],events=loops(w['steps'],g)) for w in windows] for g in [.75,1.,1.5]},f,indent=2)


if __name__=='__main__':main()
