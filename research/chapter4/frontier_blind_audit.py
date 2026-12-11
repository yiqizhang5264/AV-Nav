"""Blind scene-stratified re-reading of original HM3D frontiers and camera poses."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from frontier_pose_pair import ANCHORS, agent, angle_error, decode, nearby, sha

SEED = 'ch4-native-frontiers-v1-20261212'
EXCLUDED = set(ANCHORS) | {'p53SfW6mjZe:50', 'p53SfW6mjZe:91'}


def rank(*parts):
    return hashlib.sha256('|'.join(map(str,(SEED,)+parts)).encode()).hexdigest()


def save(path,data):
    with path.open('x') as output:
        json.dump(data,output,indent=2)


def freeze(root,out):
    master=root/'data/episode_master_index.csv'
    timeline=root/'diagnostics/module_events_02/timeline.jsonl.gz'
    with master.open() as f:
        indexed=list(csv.DictReader(f))
    by=collections.defaultdict(list)
    for ep in indexed:
        uid=ep['episode_uid']
        if uid not in EXCLUDED and ep['image_contiguous_from_zero']=='True' and int(ep['image_frame_count'])>0:
            by[ep['scene_id'],ep['success']].append(ep)
    fixed={}
    for (scene,outcome),group in sorted(by.items()):
        for ep in sorted(group,key=lambda ep:rank('episode',ep['episode_uid']))[:2]:
            uid=ep['episode_uid']; fixed[uid]=dict(uid=uid,scene=scene,success=int(outcome),category=ep['target_category'],images=ep['image_dir'],count=int(ep['image_frame_count']),episode_rank=rank('episode',uid),anchor=None,actions=[])
    with gzip.open(timeline,'rt') as f:
        for line in f:
            data=json.loads(line); uid=data['episode_uid']
            if uid not in fixed:continue
            record=fixed[uid]; rows=data['rows']; eligible=[r for r in rows if r['mode']=='explore' and r['action'] in (1,2,3) and 12<=r['policy_step']<record['count']]
            if not eligible:continue
            anchor=min(eligible,key=lambda r:rank('step',uid,r['policy_step']))['policy_step']; record['anchor']=anchor
            for r in rows:
                t=r['policy_step']
                if anchor<=t<=anchor+24:
                    record['actions'].append({k:r[k] for k in ('policy_step','action','mode','action_line')})
                    if r['mode']!='explore':break
    out.mkdir(parents=True,exist_ok=False)
    save(out/'manifest.json',dict(seed=SEED,excluded=sorted(EXCLUDED),master_sha=sha(master),timeline_sha=sha(timeline),sources={str(k):len(v) for k,v in sorted(by.items())},cohort=list(fixed.values())))


def ring_masks():
    ring=np.zeros((17,17),np.uint8); cv2.circle(ring,(8,8),5,1,3)
    outer=np.zeros_like(ring); cv2.circle(outer,(8,8),8,1,-1)
    off=outer-ring
    return ring.astype(np.float32)/ring.sum(),off.astype(np.float32)/off.sum()


def yellow_ring(panes):
    # Heatmaps have different color fields. Both must independently support the same ring.
    masks=[cv2.inRange(p,(0,171,170),(97,255,255)) for p in panes]
    x,y,w,h=cv2.boundingRect(cv2.bitwise_and(*masks))
    if w==0:return None
    x0=max(0,x-16);x1=min(1000,x+w+16);y0=max(0,y-16);y1=min(1000,y+h+16)
    on,off=ring_masks();scores=[]
    for mask in masks:
        m=mask[y0:y1,x0:x1].astype(np.float32)/255
        scores.append(cv2.filter2D(m,-1,on)-.6*cv2.filter2D(m,-1,off))
    v=np.minimum(*scores); cy,cx=np.unravel_index(v.argmax(),v.shape);best=float(v[cy,cx]);v[max(0,cy-8):cy+9,max(0,cx-8):cx+9]=-1
    margin=best-float(v.max())
    return dict(center=[int(x0+cx),int(y0+cy)],score=round(best,4),margin=round(margin,4),verified=best>=.65 and margin>=.15)


def extract(path):
    im=cv2.imread(str(path));
    if im is None or im.shape != (1000,7733,3):return dict(availability='unsupported_layout')
    panes=[im[:,2333:3333],im[:,3383:4383]]; a,b=map(agent,panes); body=None
    if a and b and a['verified'] and b['verified'] and a['degrees']==b['degrees'] and math.dist(a['center'],b['center'])<=1.5:
        body=dict(uv=a['center'],yaw=a['degrees'])
    ring=yellow_ring(panes); planned=None
    if ring and ring['verified']:
        proposal=decode(im[:,4433:5433],nearby(*ring['center'],1),'frontier')
        if proposal and proposal['verified']:planned=proposal['degrees']
    return dict(availability='decoded_layout',body=body,ring=ring,planned=planned)


def measure(manifest,out):
    frozen=json.loads(manifest.read_text()); out.mkdir(exist_ok=False,parents=True)
    with (out/'windows.jsonl').open('x') as stream:
        for ep in frozen['cohort']:
            steps=[]
            for r in ep['actions']:
                p=Path(ep['images'])/f"{r['policy_step']}.jpg"; evidence=extract(p) if p.is_file() else dict(availability='missing_image'); steps.append(dict(**r,**evidence,sha256=sha(p) if p.is_file() else None))
                if len(steps)==1 and (not evidence.get('ring') or not evidence['ring']['verified'] or evidence.get('planned') is None):break
            stream.write(json.dumps(dict(uid=ep['uid'],scene=ep['scene'],success=ep['success'],anchor=ep['anchor'],steps=steps))+'\n');stream.flush()
    save(out/'origin.json',dict(manifest=str(manifest),manifest_sha256=sha(manifest),script_sha256=sha(Path(__file__))))


def adjudicate(ep,gate=.5):
    rows=ep['steps']; out=dict(uid=ep['uid'],scene=ep['scene'],success=ep['success']);
    if not rows:return dict(**out,fate='no_eligible_explore_action')
    if rows[0].get('planned') is None:return dict(**out,fate='anchor_ring_or_bearing_unreadable')
    uv=rows[0]['ring']['center']; yaw=rows[0]['planned']; unknown=0
    for j,r in enumerate(rows):
        ring=r.get('ring');body=r.get('body'); same=ring and ring['verified'] and math.dist(ring['center'],uv)<=7
        if ring and ring['verified'] and not same:return dict(**out,fate='spatial_target_switched',j=j,prior_unknown=unknown)
        if not same or not body:unknown+=1
        if body and math.dist(body['uv'],uv)/20<=gate:
            return dict(**out,fate='arrival_fully_tracked' if unknown==0 else 'arrival_with_gaps',j=j,prior_unknown=unknown,distance_m=math.dist(body['uv'],uv)/20,initial_yaw=yaw,gap=angle_error(yaw,body['yaw']),current_gap=angle_error(r['planned'],body['yaw']) if same and r.get('planned') is not None else None)
        if r['mode']!='explore':return dict(**out,fate='mode_switched',j=j,prior_unknown=unknown)
    return dict(**out,fate='horizon_or_episode_end',j=len(rows)-1,prior_unknown=unknown)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('operation',choices=['seal','measure','summary']);ap.add_argument('input',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();cv2.setNumThreads(1)
    if a.operation=='seal': freeze(a.input,a.output)
    elif a.operation=='measure': measure(a.input,a.output)
    else:
        raw=[json.loads(l) for l in a.input.read_text().splitlines()];save(a.output,{str(g):[adjudicate(x,g) for x in raw] for g in [.43,.50,.57]})


if __name__=='__main__':
    main()
