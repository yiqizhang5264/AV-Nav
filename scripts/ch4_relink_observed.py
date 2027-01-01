"""Measure the delayed-link and stand subroutines on archived observations.

This is a fixed-input component diagnostic, never a live result. No goal
annotations enter the decision. Output metrics of the source run are not read.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

import ch4_relink as rel
from ch4_assoc_env import check, digest, load, save


def examine(root, serial):
    rebuild = load(root/'rebuild.json')
    ref = Path(rebuild['source_run'])
    path = ref/'active/events.jsonl'
    check(digest(path) == rebuild['input_sha'], 'events')
    raw = list(map(json.loads,path.read_bytes().splitlines()))
    obs = [r for r in raw if r['event']=='obs']
    actions = [r['action'] for r in map(json.loads,(ref/'prefix.jsonl').read_bytes().splitlines())]
    entries = [(r['t'],q) for r in raw if r['event']=='native_binding' and r['live_ids']==[serial]
               for q in r['queries'] if q.get('id')==serial and q['result']=='committed' and q['asked']]
    check(len(entries)==1, 'requires one committed yes')
    t0, receipt = entries[0]
    frames, edges, rows = [], [], []
    supplemental=root/'exact_outline.npz'
    masks=np.load(supplemental) if supplemental.is_file() else None
    check(len(obs)==rebuild['verified_sensor_steps']==len(rebuild['frames']), 'need all frames')
    c=rel.Controller.__new__(rel.Controller)
    for t, r in enumerate(obs):
        data=root/f't{t}.npz'
        check(digest(data)==rebuild['frames'][t]['sha256'] and t==r['t'],'input hash')
        with np.load(data) as item:
            frame=tuple(item[k] for k in ('pose','axes','depth'))
            frames.append(frame)
            xy=frame[0][:2]
            if t and actions[t-1]==1 and math.dist(xy,frames[-2][0][:2])<.1:
                edges=(edges+[(frames[-2][0][:2],obs[t-1]['yaw'])])[-12:]
            if t<t0 or not r['boxes']:
                continue
            f=float(item['f'])
            if masks is None:
                raw_masks=item['raw_masks']
            else:
                raw_masks=masks[str(t)]
                if raw_masks.ndim==2:
                    raw_masks=raw_masks[None]
                check(len(raw_masks)==len(item['boxes']), 'mask count')
            boxes=[dict(box=b,mask=m) for b,m in zip(item['boxes'],raw_masks)]
            views=[rel.ev.observation(frame,b,f) for b in boxes]
            if t==t0:
                i=receipt['index']
                key=rel.rec.digest(rel.rec.outline(item['rgb'],boxes[i]['mask']))
                check(key==receipt['mask_digest'],'anchor mask')
                anchor=rel.ev.TriggerView('',0,t,i,views[i])
                points=rel.ev.signal._reduced(rel.rec.points(anchor.view))
                continue
        idx,scores=rel.single(points,views)
        row=dict(t=t,idx=idx,scores=scores,xy=xy,yaw=r['yaw'],pitch=r['pitch'],source_action=actions[t],
                 after_stall=bool(actions[t-1]==1 and math.dist(xy,frames[-2][0][:2])<.1))
        rows.append(row)
        shared=None
        if idx is not None:
            shared,info=rel.link(anchor,views[idx],points)
            row.update(association=info,linked=shared is not None)
        clouds=[points]
        if shared is not None:
            clouds.append(shared)
            row['shared_points']=len(shared)
        g=rel.base.measured_bounds(clouds[-1],frame[0],f)
        c.frames,c.xy,c.phase=frames,xy,'native'
        grid,approved,proof=c._grid(g)
        score=rel.stand.score(xy,clouds)
        viable=(.6<score[:,0]) & (score[:,0]<1.)
        if shared is not None:
            should_try=bool(viable.all() and (row['after_stall'] or (score[:,1]>.85).all()))
        else:
            guard=next((v for v in raw if v['t']==t and v['event']=='native_guard'),{})
            should_try=bool(row['after_stall'] and .6<guard.get('distance_m',0)<1. and actions[t]==0)
        row.update(offset_geometry_trigger=should_try,score=score,edges=len(edges),approved=len(approved),
                   origin_ok=rel.stand.safe(grid,approved,xy,xy),proof=proof)
        if should_try:
            row['choices']=rel.stand.options(grid,approved,xy,r['yaw'],clouds,edges,499-t)
    return dict(kind='fixed observations geometry only; no semantic re-query, no new terminal outcome',
                service_masks=digest(supplemental) if masks is not None else None,
                source=str(ref),sha=digest(path),serial=serial,source_t=t0,mask_verified=True,points=len(points),
                sensor_steps=len(obs),script=digest(__file__),
                commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('serial', type=int)
    parser.add_argument('out', type=Path)
    args=parser.parse_args()
    result=examine(args.root,args.serial)
    save(args.out,result)
    print(result['source_t'],result['points'])
    for r in result['rows']:
        print(r['t'],r['idx'],r.get('linked'),r['score'],r['origin_ok'],r.get('choices',[])[:1])
