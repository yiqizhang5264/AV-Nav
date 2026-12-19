"""Frozen 69 endpoint check, not the live planner. Never use the outcomes to choose poses."""
from pathlib import Path
import sys,json,math,csv
import numpy as np
from ch4_axis90 import select_window,turn
from ch4_sector_review import Station,make_plan
from ch4_local_sector import _radius
from ch4_sector_live import conv

def main(src,frames,scores,out):
    with (src/'active/events.jsonl').open() as f:
        log=next(e for e in map(json.loads,f) if e['event']=='proposal')
    g=json.loads((src/'active/signal'/f"t{log['t']:04d}_box00"/'geometry.json').read_bytes())
    g.update({k:np.array(g[k]) for k in ('center','front','tangent')})
    arcs=log['report']['arcs']
    rows=json.loads(frames.read_bytes())
    xy=np.array([v['xy'] for v in rows])
    p=xy-g['center']
    bearings=np.degrees(np.arctan2(p[:,1],p[:,0]))
    angles=(bearings-g['front_yaw_deg']-arcs[0][0])%360+arcs[0][0]
    start=np.array(json.loads((src/'prefix.jsonl').read_bytes().splitlines()[log['t']])['gps'])
    win,refs,detail=select_window(g,arcs,angles,xy,[-start[2],-start[0]])
    Q=[Station(tuple(x),a,math.dist(x,g['center']),r['margin'],True) for x,a,r in zip(xy,angles,rows)]
    d={a:_radius(g,a)for a in refs}
    plan=make_plan('prior','geometry','couch',1,log['t'],win,d.get,Q,ideal_refs=refs)
    selected=[Q.index(s) for s in plan.goals]
    ids=[np.flatnonzero(np.abs((bearings-a+180)%360-180)<=45).tolist()for a in detail['geometric']]
    # Evaluate only after freezing selection.
    with scores.open(encoding='utf-8-sig')as f:
        outcomes=list(csv.DictReader(f))
    assert len(rows)==len(outcomes) and all(int(x['id'])==i for i,x in enumerate(outcomes))
    report=dict(t=log['t'],sector=detail,counts=list(map(len,ids)),selection=selected,
           selected_angles=[round(angles[k],3)for k in selected],
           criterion_met=[k for k in selected if outcomes[k]['useful']=='True'],
           included_met=[[k for k in v if outcomes[k]['useful']=='True'] for v in ids])
    print(json.dumps(report,default=conv))
    with out.open('x')as f:json.dump(report,f,indent=1,default=conv)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
