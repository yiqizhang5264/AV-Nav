"""Replay the deployed DINO fallback with original and delimiter-complete captions on the frozen frontier cameras on CPU."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np


RUNS=Path('/home/zyq/AV-Nav/runs')
SRC=RUNS/'ch4_historical_frontier_arrival_cameras01'
SUMMARY=RUNS/'ch4_historical_frontier_arrival_review01/summary.json'
ALIASES={'chair':'chair','sofa':'couch','toilet':'toilet','plant':'potted plant','bed':'bed','tv_monitor':'tv'}


def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def read(p):return json.loads(p.read_bytes())


def save(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)


def main(a):
    import torch
    from av_nav.dino_service import Service
    from vlfm.vlm.detections import ObjectDetections
    from vlfm.vlm.server_wrapper import image_to_str,str_to_image
    cfg=Path('/home/zyq/BeliefMapNav-repro/GroundingDINO-torch26/groundingdino/config/GroundingDINO_SwinT_OGC.py')
    weights=Path('/home/zyq/vlfm/data/groundingdino_swint_ogc.pth')
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    if torch.cuda.is_available():raise ValueError('Run in an isolated CPU environment')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    data=read(SRC/'design.json');summary=read(SUMMARY)
    if summary['design_sha']!=sha_file(SRC/'design.json'):raise ValueError('Physical fork population changed')
    lookup={}
    for c in data['cases']:
        pair=read(SRC/(c['uid'].replace(':','_')+'_'+str(c['t']))/'paired.json')
        for role,obs in [('actual',pair['source']),('map_end',(pair['turned'] or [pair['source']])[-1]),('ordinary_end',(pair['route'] or [pair['source']])[-1])]:
            is_control=c['arm']=='instrument_control'
            if not is_control and any(d['confidence']>=.8 for d in obs['boxes']):continue
            key=(obs['rgb_sha'],ALIASES[pair['category']])
            meta=lookup.setdefault(key,dict(rgb_path=obs['rgb_path'],rgb_sha=obs['rgb_sha'],target=key[1],locations=[]))
            meta['locations'].append(dict(uid=c['uid'],t=c['t'],role=role,control=is_control,legal_pixels=obs['legal_pixels']))
    plan=dict(cameras=list(lookup.values()),program=sha_file(__file__),source=summary['design_sha'],
              service=sha_file(inspect.getfile(Service)),detections=sha_file(inspect.getfile(ObjectDetections)),config=sha_file(cfg),weights=sha_file(weights),
              runtime=dict(torch=str(torch.__version__),python=sys.executable,device='cpu',threads=4),
              registration='All 11 actual/map/original-route endpoint views with no YOLO >=0.80; same physical pixels deduplicated only for identical targets. Add the independent positive sensor control. Native input JPEG 90, same model parameters; compare original bare alias and exactly one space+period, without any live concurrent requests. Threshold 0.4.',
              interpretation='CPU inference technology control. Viable outputs are proposals until associated with a legal instance. No online task rerun.')
    f=out/'protocol.json'
    if f.exists():
        if read(f)!=plan:raise ValueError('Registration changed')
    else:save(f,plan)
    model=Service(device='cpu',config_path=str(cfg),weights_path=str(weights))
    original=ObjectDetections.filter_by_class;records=[]
    def observe(self,classes):
        records.append(dict(whitelist=classes,raw=self.to_json()))
        return original(self,classes)
    for i,case in enumerate(plan['cameras']):
        path=out/f'{i:03d}.json'
        if path.exists():continue
        rgb=cv2.cvtColor(cv2.imread(case['rgb_path']),cv2.COLOR_BGR2RGB)
        if hashlib.sha256(rgb.tobytes()).hexdigest()!=case['rgb_sha']:raise ValueError('Physical source changed')
        decoded=str_to_image(image_to_str(rgb,quality=90))
        arms={}
        for name,caption in [('deployed',case['target']),('delimiter',case['target']+' .')]:
            records.clear();ObjectDetections.filter_by_class=observe
            start=time.monotonic()
            try:out_det=model.predict(decoded,caption)
            finally:ObjectDetections.filter_by_class=original
            if len(records)!=1:raise ValueError('DINO service did not make one whitelist filter')
            pre=out_det.to_json();out_det.filter_by_class([case['target']]);out_det.filter_by_conf(.4)
            arms[name]=dict(caption=caption,service_filter=records[0],service_output=pre,final=out_det.to_json(),cpu_s=time.monotonic()-start)
        save(path,dict(case=case,arms=arms));print(i,case['target'],[len(arms[v]['final']['phrases']) for v in arms],flush=True)
    save(out/'complete.json',dict(n=len(lookup),protocol=sha_file(f)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('out',type=Path);main(ap.parse_args())