"""Measure deployed-SAM and native contour review on every surviving DINO fallback camera."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

import frontier_arrival_cameras as arrival
import frontier_arrival_review as review
import historical_longitudinal as history
import historical_explore_views as h
import source_views as v


def physical(a):
    while not (a.dino/'complete.json').exists():time.sleep(5)
    protocol=h.read(a.dino/'protocol.json');queries=h.read(a.dino/'complete.json')
    if queries['protocol']!=h.sha(a.dino/'protocol.json'):raise ValueError('DINO case registry changed')
    a.out.mkdir(exist_ok=False,parents=True)
    refs=h.read(arrival.SPLIT/'manifest.json')['entries'];rows={i['episode_uid']:i for i in csv.DictReader(arrival.MASTER.open(encoding='utf-8-sig'))}
    movements={(c['uid'],c['t']):c for c in h.read(a.cameras/'design.json')['cases']}
    all_trials=[]
    for i in range(queries['n']):
        case=h.read(a.dino/f'{i:03d}.json')
        if case['case']!=protocol['cameras'][i]:raise ValueError('Changed input camera')
        key=case['case']['locations'][0];uid=key['uid'];t=key['t'];r=rows[uid];turns=movements[uid,t]['turns']
        base=h.read(a.cameras/(uid.replace(':','_')+'_'+str(t))/'paired.json')
        location={'actual':base['source'],'map_end':(base['turned'] or [base['source']])[-1],'ordinary_end':(base['route'] or [base['source']])[-1]}[key['role']]
        rec=dict(i=i,case=case['case'],arms={},goal_map=base['goal_map'])
        for arm,d in case['arms'].items():
            boxes=d['final'];rec['arms'][arm]=[]
            for xy,conf,phrase in zip(boxes['boxes'],boxes['logits'],boxes['phrases']):
                rec['arms'][arm].append(dict(xyxy_norm=xy,confidence=conf,phrase=phrase))
        if not any(rec['arms'].values()):
            all_trials.append(rec);continue
        done=False
        while not done:
            if arrival.LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(a.gpu)<6144:time.sleep(6);continue
            with arrival.LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if arrival.LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(a.gpu)<6144:continue
                sim,ep,_,_,tilt,table,goals=history.setup(r,a.gpu)
                try:
                    legal=sorted(x['semantic_id'] for x in goals['goals'] if not x['reasons'])
                    if sorted(base['goal_map']['legal'])!=legal:raise ValueError('Goal mapping differs')
                    seq=h.mode_actions(r);agent=sim.get_agent(0);v.set_start(agent,ep)
                    actions=[k for _,k in seq[:t]]
                    if key['role']=='map_end':actions+=turns
                    if key['role']=='ordinary_end':actions += [k for _,k in seq[t:t+len(turns)]]
                    for k in actions:h.actuate(agent,k,tilt)
                    raw=sim.get_sensor_observations();rgb=v.rgb_only(raw);labels=raw['semantic']
                    if [v.sha(x.tobytes()) for x in (rgb,raw['depth'],labels)]!=[location[x] for x in ('rgb_sha','depth_sha','sem_sha')]:raise ValueError('Endpoint physical RGB/depth/instance changed')
                    name=a.out/f'{i:03d}_rgb.png'
                    v.cv2.imwrite(str(name),v.cv2.cvtColor(rgb,v.cv2.COLOR_RGB2BGR));rec.update(rgb_path=str(name),rgb_sha=location['rgb_sha'])
                    service=v.Services(a);encoded=v.wire.image_to_str(rgb,quality=90);H,W=labels.shape
                    for arm,values in rec['arms'].items():
                        for j,b in enumerate(values):
                            box=(np.array(b['xyxy_norm'])*[W,H,W,H]).tolist()
                            mask=service.mask(encoded,{'xyxy':box},labels.shape)
                            ref={}
                            for s in legal:
                                instance=labels==s;overlap=int((instance&mask).sum());union=int((instance|mask).sum())
                                ref[s]=dict(iou=overlap/max(1,union),intersection=overlap,pixels=int(instance.sum()))
                            dest=a.out/f'{i:03d}_{arm}_{j}.png';v.cv2.imwrite(str(dest),mask.astype(np.uint8)*255)
                            hist_ids,hist_n=np.unique(labels[mask],return_counts=True);best=int(hist_ids[np.argmax(hist_n)]) if len(hist_ids) else None
                            b.update(sam_sha=v.sha(mask.astype(np.uint8).tobytes()),sam_path=str(dest),box=box,mask_pixels=int(mask.sum()),legal=ref,
                                     matched=[s for s,val in ref.items() if val['iou']>=.5],dominant_id=best,dominant_name=table.get(best,{}).get('category'),
                                     measured_depth_median=float(np.median(raw['depth'][mask])) if mask.any() else None)
                    done=True
                finally:sim.close()
            time.sleep(1)
        all_trials.append(rec)
    v.dump(a.out/'physical.json',dict(protocol=h.sha(a.dino/'protocol.json'),code=h.sha(Path(__file__)),cases=all_trials))


def verify(a):
    import cv2
    while not (a.out/'physical.json').exists():time.sleep(5)
    src=h.read(a.out/'physical.json')
    sys.path.insert(0,str(review.LIB))
    from expanded_reviews import HELPER_SHA,NativeTransport,load_helper
    from view_seed_stability import SeededTransport
    hf=load_helper(review.HELPER,'arrival_dino_review',HELPER_SHA);reviewer,parser=hf.native(review.DEPLOY)
    reviewer.model=hf.MODEL;reviewer.request_kwargs={'extra_body':{'chat_template_kwargs':{'enable_thinking':False}}}
    (a.out/'requests').mkdir(exist_ok=True)
    tx=NativeTransport(hf,parser,'http://127.0.0.1:17660/v1',a.out/'requests',[review.RUNS/'ch4_historical_frontier_arrival_review01/requests'],review.RUNS/'ch4_20261211_split/offline_qwen_serial.lock',False)
    for entry in src['cases']:
        for boxes in entry['arms'].values():
            for box in boxes:
                if not box['mask_pixels']:continue
                mask=(cv2.imread(box['sam_path'],cv2.IMREAD_GRAYSCALE)>0).astype('uint8')
                rgb=cv2.cvtColor(cv2.imread(entry['rgb_path']),cv2.COLOR_BGR2RGB)
                if v.sha(rgb.tobytes())!=entry['rgb_sha'] or v.sha(mask.tobytes())!=box['sam_sha']:raise ValueError('RGB or SAM mask changed')
                contours,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
                image=cv2.drawContours(rgb.copy(),contours,-1,(255,0,0),2)
                reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(tx,173)))
                reviewer.detection_refinement(image,box['phrase']);proof=dict(tx.last)
                if h.read(a.out/'requests'/(proof['request_sha256']+'.json'))['jpeg_sha256']!=proof['jpeg_sha256']:raise ValueError('Native review serialization mismatch')
                box['qwen']=dict(verdict=proof['parsed'],parse_ok=proof['parse_ok'],request=proof['request_sha256'])
    v.dump(a.out/'complete.json',dict(physical_sha=h.sha(a.out/'physical.json'),cases=src['cases']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['physical','verify'])
    for k in ['dino','cameras','out']:p.add_argument(k,type=Path)
    for k,vv in [('gpu',2),('yolo-port',17661),('sam-port',17662)]:p.add_argument('--'+k,type=int,default=vv)
    a=p.parse_args()
    if a.mode=='verify':verify(a)
    else:
        rt=h.read(v.RESEARCH/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
        sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/'checkout/beliefmapnav_failure_research/scripts'),*filter(None,rt['paths'])]
        import cv2,habitat_sim as hs,magnum as mn,requests
        import probe_semantic_windows as sem,probe_habitat_motion as motion,probe_action_geometry as geo
        from vlfm.vlm import server_wrapper as wire
        v.cv2,v.np,v.hs,v.sem,v.requests,v.wire=cv2,np,hs,sem,requests,wire
        h.np,h.mn,h.geo,h.motion=np,mn,geo,motion
        cv2.setNumThreads(1);physical(a)