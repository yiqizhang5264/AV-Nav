"""Compare the actual native camera against the frozen frontier bearing at every observed near-station interval."""
import argparse
from collections import Counter
import csv
import fcntl
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

import historical_longitudinal as history
import historical_explore_views as h
import source_views as v


RUNS=Path('/home/zyq/AV-Nav/runs')
FRONT=RUNS/'ch4_historical_frontier_all20a'
CAM=RUNS/'ch4_historical_longitudinal_20a'
SPLIT=RUNS/'ch4_20261211_split/history20_blind_v1'
SOURCE=FRONT/'arrival_context01.json'
COORD=FRONT/'numeric_title_measured01.json'
MASTER=v.RESEARCH/'data/episode_master_index.csv'
LOCK=RUNS/'ch4_view_gpu2.lock'


def angle(x):
    return (x+180)%360-180


def yaw(rot):
    w,x,y,z=v.sem.q_wxyz(rot)
    return math.degrees(math.atan2(2*(w*y+x*z),1-2*(y*y+z*z)))


def design(out):
    if h.sha(SOURCE)!='aa046cef928523b37f687bb75e87685a323740a462aa2eda5e01afd380db6f2f' or h.sha(COORD)!='4c662bb2bb2dab627f28246704f9b267f35740d9d64edd83789fd1c852f092c6':
        raise ValueError('Near-station evidence changed')
    data=h.read(SOURCE);near={e['uid']:{x['t']:x for x in e['near']} for e in h.read(COORD)['episodes']}
    cases=[]
    for x in data['intervals']:
        if x['threshold']!=.5:continue
        n=near[x['uid']][x['first']]
        signed=angle(n['current_best_yaw']-n['body']['yaw'])
        if signed==-180:signed=180
        if signed%30 or abs(signed)!=x['first_gap_deg']:raise ValueError('Unexpected discrete bearing')
        cases.append(dict(uid=x['uid'],t=x['first'],end=x['last'],arm='arrival',station=n['xy'],
                          map_yaw=n['current_best_yaw'],actual_yaw=n['body']['yaw'],signed=signed,
                          turns=([2]*int(signed/30) if signed>=0 else [3]*int(-signed/30)),
                          target_camera='map bearing at current body location',jpeg_sha=n['jpeg_sha']))
    if len(cases)!=11:raise ValueError('Near-station population changed')
    cases.append(dict(uid='Nfvxx8J5NCo:56',t=46,arm='instrument_control',turns=[],signed=0,
                      target_camera='previously observed one strong legal chair, checks sensitivity only'))
    spec=dict(near_sha=h.sha(SOURCE),coordinates_sha=h.sha(COORD),program=h.sha(Path(__file__)),
              cases=cases,selection='All 11 first pre-action frames at <=0.50 m in the sampled 20. No target or outcome filter.',
              actions='Shortest 30-degree native turn sequence at fixed body position and pitch, left on 180-degree tie. Re-render source and original route at each equal cost. No translation toward the station. Compare intermediate exposures separately.',
              outcome='Per-instance legal categorized pixels, >=1 and >=100, YOLO target scores, SAM IoU >=.5; original prompt review on any >=.8 endpoint box. Report unmapped targets, no queries, timing, lost and gained evidence. No terminal intervention.')
    v.dump(out/'design.json',spec)
    return cases


def physical(row,ref,cases,a):
    uid=row['episode_uid'];base=h.read(CAM/uid.replace(':','_')/'trajectory.json')
    seq=h.mode_actions(row); category=row['target_category']
    if ref['action_bytes_sha256']!=v.sha(bytes(k for _,k in seq)):raise ValueError('Independent action sequence changed')
    sim,ep,_,_,tilt,table,goal=history.setup(row,a.gpu)
    legal=sorted(g['semantic_id'] for g in goal['goals'] if not g['reasons'])
    if legal!=sorted(base['goal_map']['legal']) or goal['aligned']!=base['goal_map']['complete']:raise ValueError('Goal mapping drift')
    service=v.Services(a);agent=sim.get_agent(0);cache={}
    def reset(t):
        v.set_start(agent,ep)
        for _,k in seq[:t]:h.actuate(agent,k,tilt)
    def observe(dest,key,orig_t=None):
        raw=sim.get_sensor_observations();rgb=v.rgb_only(raw);labels=raw['semantic'];st=agent.get_state()
        signature=dict(rgb_sha=v.sha(rgb.tobytes()),depth_sha=v.sha(raw['depth'].tobytes()),sem_sha=v.sha(labels.tobytes()))
        pose=dict(body_xyz=st.position.tolist(),cam_xyz=st.sensor_states['rgb'].position.tolist(),
                  body_q=v.sem.q_wxyz(st.rotation),cam_q=v.sem.q_wxyz(st.sensor_states['rgb'].rotation))
        if orig_t is not None:
            old=base['observations'][str(orig_t)]
            if any(old[k]!=val for k,val in signature.items()) or old['binding']['state']=='unbound':
                raise ValueError('Source or ordinary camera failed frozen RGB/depth/semantic registration')
        rgb_key=signature['rgb_sha']
        if rgb_key in cache:
            boxes,masks=cache[rgb_key]
        else:
            enc,boxes=service.target_boxes(rgb,category);masks=[service.mask(enc,box,labels.shape) for box in boxes]
            cache[rgb_key]=(boxes,masks)
        det=[]
        for i,(box,mask) in enumerate(zip(boxes,masks)):
            hits=[dict(id=sid,mask_iou=float((mask&(labels==sid)).sum()/max(1,(mask|(labels==sid)).sum()))) for sid in legal]
            entry=dict(**box,mask_pixels=int(mask.sum()),matched=[v['id'] for v in hits if v['mask_iou']>=.5],ious=hits)
            if box['confidence']>=.8:
                maskfile=dest/(key+'_mask_'+str(i)+'.png')
                if not v.cv2.imwrite(str(maskfile),mask.astype(np.uint8)*255):raise ValueError('Cannot save high-confidence mask')
                entry['mask_path']=str(maskfile);entry['mask_sha']=v.sha(mask.astype(np.uint8).tobytes())
            det.append(entry)
        rgbfile=dest/(key+'.png')
        if not v.cv2.imwrite(str(rgbfile),v.cv2.cvtColor(rgb,v.cv2.COLOR_RGB2BGR)):raise ValueError('Cannot save physical observation')
        return dict(**signature,**pose,rgb_path=str(rgbfile),comparable=orig_t,legal_pixels={sid:int(np.count_nonzero(labels==sid)) for sid in legal},boxes=det)
    try:
        for c in cases:
            t=c['t'];d=a.out/(uid.replace(':','_')+'_'+str(t));d.mkdir()
            reset(t);raw=sim.get_sensor_observations();registered=base['observations'][str(t)]
            if v.sha(v.rgb_only(raw).tobytes())!=registered['rgb_sha']:raise ValueError('Changed source camera')
            if c.get('jpeg_sha',registered['jpeg_sha'])!=registered['jpeg_sha']:raise ValueError('Archived image does not match arrival')
            source=observe(d,'actual',t);old_yaw=yaw(agent.get_state().rotation)
            turned=[];ordinary=[]
            for j,action in enumerate(c['turns'],1):
                h.actuate(agent,action,tilt);obs=observe(d,'turn'+str(j))
                if math.dist(obs['body_xyz'],source['body_xyz'])>1e-5 or math.dist(obs['cam_xyz'],source['cam_xyz'])>1e-5:raise ValueError('Turn translated camera')
                measured=angle(yaw(agent.get_state().rotation)-old_yaw)
                if abs(angle(measured-(30 if action==2 else -30)*j))>.05:raise ValueError('Physical turn sign or amplitude differs')
                obs.update(achieved_turn_deg=measured,action=action);turned.append(obs)
            reset(t)
            for j in range(1,len(c['turns'])+1):
                if t+j>=len(seq):break
                action=seq[t+j-1][1];h.actuate(agent,action,tilt)
                obs=observe(d,'route'+str(j),t+j);obs.update(action=action,mode=seq[t+j][0]);ordinary.append(obs)
            v.dump(d/'paired.json',dict(case=c,source=source,turned=turned,route=ordinary,cost=len(c['turns']),
                     category=category,goal_map=base['goal_map'],historical_frame_reg=registered['binding']))
            print(uid,t,'physical cameras complete',flush=True)
    finally:sim.close()


def execute(a):
    reg=SPLIT/'registration.json';ind=SPLIT/'manifest.json'
    if h.sha(reg)!=history.REGISTRATION or h.sha(ind)!=history.INDEPENDENT or h.sha(MASTER)!=h.read(reg)['master_sha256']:raise ValueError('Historical assets changed')
    a.out.mkdir(parents=True,exist_ok=False);cases=design(a.out)
    rows={r['episode_uid']:r for r in csv.DictReader(MASTER.open(encoding='utf-8-sig'))}
    refs={r['uid']:r for r in h.read(ind)['entries']}
    for uid in dict.fromkeys(c['uid'] for c in cases):
        while True:
            if LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(a.gpu)<6144:time.sleep(6);continue
            with LOCK.open('a') as fp:
                fcntl.flock(fp,fcntl.LOCK_EX)
                if LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(a.gpu)<6144:continue
                physical(rows[uid],refs[uid],[c for c in cases if c['uid']==uid],a)
            time.sleep(1)
            break
    v.dump(a.out/'complete.json',dict(cases=len(cases),design_sha=h.sha(a.out/'design.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    for k,default in [('gpu',2),('yolo-port',17661),('sam-port',17662)]:p.add_argument('--'+k,type=int,default=default)
    a=p.parse_args()
    rt=h.read(v.RESEARCH/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/'checkout/beliefmapnav_failure_research/scripts'),*filter(None,rt['paths'])]
    import cv2, habitat_sim as hs, magnum as mn, requests
    import probe_semantic_windows as sem, probe_habitat_motion as motion, probe_action_geometry as geo
    from vlfm.vlm import server_wrapper as wire
    v.cv2,v.np,v.hs,v.sem,v.requests,v.wire=cv2,np,hs,sem,requests,wire
    h.np,h.mn,h.geo,h.motion=np,mn,geo,motion
    cv2.setNumThreads(1);execute(a)