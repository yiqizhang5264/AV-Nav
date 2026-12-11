"""Resolve camera-occluded markers using independently transcribed numeric image titles."""
import argparse
import json
import math
from pathlib import Path

import cv2

from frontier_pose_pair import angle_error, decode, nearby, sha


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def resolve(directory, windows):
    key=json.loads((directory/'blind_key.json').read_text());labels=json.loads((directory/'transcription.json').read_text())['xy']
    assert len(key)==len(labels)
    results=[]
    for number,(m,(x,y)) in enumerate(zip(key,labels),1):
        p=Path(m['source']);assert number==m['number'] and m['sha256']==sha(p)
        uv=[int(500-y*20),int(500-x*20)];ep=windows[m['uid']]; r=next(z for z in ep['steps'] if z['policy_step']==m['t']);yaw=decode(cv2.imread(str(p))[:,4433:5433],nearby(*uv,1),'frontier')
        results.append(dict(**m,xy=[x,y],uv=uv,yaw=yaw,heading=r['body']['yaw'],start=ep['anchor']))
    return results


def moving(ep,labels,gate):
    rows=ep['steps'];base=dict(uid=ep['uid'],success=ep['success'],scene=ep['scene'])
    if not rows or rows[0].get('planned') is None:return dict(**base,state='no_decodable_anchor')
    at_start=labels.get((ep['uid'],rows[0]['policy_step']));u0=rows[0]['ring']['center'];prior_unknown=0
    for j,r in enumerate(rows):
        label=labels.get((ep['uid'],r['policy_step']));ring=r.get('ring');body=r.get('body');uv=None;delta=None;yaw=None
        if label:
            uv=label['uv'];yaw=label['yaw']['degrees'] if label['yaw']['verified'] else None
            if at_start: delta=math.dist(at_start['xy'],label['xy'])
        elif ring and ring['verified']:
            uv=ring['center']; yaw=r.get('planned')
        if uv is None: prior_unknown+=1
        if uv is not None:
            if delta is None:delta=math.dist(u0,uv)/20
            if delta>.35+1e-6:return dict(**base,state='switch',j=j,prior_unknown=prior_unknown)
            dist=None if body is None else math.dist(uv,body['uv'])/20
            if dist is not None and dist<=gate+1e-9:
                return dict(**base,state='reached',j=j,t=r['policy_step'],prior_unknown=prior_unknown,dist=dist,drift=delta,source='title' if label else 'dual_ring',initial_gap=angle_error(body['yaw'],rows[0]['planned']),gap=None if yaw is None else angle_error(body['yaw'],yaw))
        if r['mode']!='explore':return dict(**base,state='mode_switched',j=j,prior_unknown=prior_unknown)
    return dict(**base,state='end_or_horizon',prior_unknown=prior_unknown)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('windows',type=Path);ap.add_argument('output',type=Path);ap.add_argument('title_dirs',type=Path,nargs='+');a=ap.parse_args()
    w={x['uid']:x for x in read_jsonl(a.windows)};l=[x for directory in a.title_dirs for x in resolve(directory,w)]; labels={(x['uid'],x['t']):x for x in l};assert len(l)==len(labels)
    with a.output.open('x') as f:
        json.dump(dict(transcriptions=l,gates={str(g):[moving(ep,labels,g) for ep in w.values()] for g in [.43,.50,.57]}),f,indent=2)


if __name__=='__main__':
    main()
