"""Bind all 23 late in-range staircase observations and five prior navigation controls on the full original route."""
from collections import Counter
import csv
import fcntl
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np

import frontier_arrival_cameras as ac
import historical_longitudinal as hx
import historical_explore_views as h
import source_views as v


def collect(out):
    uid='XB4GS9ShBRE:19';out.mkdir(exist_ok=False)
    windows=set(range(410,438));wanted={0,149,331}|windows
    source=ac.SPLIT/'manifest.json';master=ac.MASTER
    ref=next(r for r in h.read(source)['entries'] if r['uid']==uid)
    with master.open(encoding='utf-8-sig') as f:row=next(r for r in csv.DictReader(f) if r['episode_uid']==uid)
    seq=h.mode_actions(row);document=h.read(ac.CAM/uid.replace(':','_')/'trajectory.json');spec=SimpleNamespace(yolo_port=17661,sam_port=17662)
    v.dump(out/'registration.json',dict(uid=uid,times=sorted(wanted),source=h.sha(source),script=h.sha(Path(__file__)),
         scope='All 23 pre-action viewpoints at t415–437 previously measured within legal STOP range, plus t410–414 and three binding controls. Detector/semantic overlap from original physical cameras, independent of whether any proposal exists. Do not equate visible objects with the active goal-point identity.'))
    while True:
        if ac.LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(2)<6144:time.sleep(5);continue
        with ac.LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if ac.LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(2)<6144:continue
            sim,ep,group,cam,tilt,table,g= hx.setup(row,2)
            try:
                frames,integrity=hx.verify_poses(row,sim,ep,seq,cam,tilt,group,ref,wanted)
                legal=sorted(a['semantic_id'] for a in g['goals'] if not a['reasons'])
                detector=hx.Detector(v.Services(spec),row['target_category'],{f['rgb_sha'] for f in frames.values()})
                a=sim.get_agent(0);v.set_start(a,ep);results=[]
                for t,(mode,act) in enumerate(seq):
                    if t in wanted:
                        f=frames[t];stored=document['observations'].get(str(t))
                        if stored and any(f[k]!=stored[k] for k in ('rgb_sha','depth_sha','sem_sha','jpeg_sha')):raise ValueError('Previous camera binding differs')
                        raw=sim.get_sensor_observations();rgb=v.rgb_only(raw);labels=raw['semantic']
                        if v.sha(rgb.tobytes())!=f['rgb_sha'] or v.sha(labels.tobytes())!=f['sem_sha']:raise ValueError('Changed camera')
                        item=dict(t=t,mode=mode,action=act,frame=f,legal_pixels={sid:int((labels==sid).sum()) for sid in legal},boxes=None)
                        if f['binding']['state']!='unbound':
                            det,_=detector.observe(rgb,labels,legal,table);item['boxes']=det
                        results.append(item)
                    h.actuate(a,act,tilt)
                v.dump(out/'complete.json',dict(uid=uid,legally_mapped=g['aligned'],integrity=integrity,frames=results,calls=dict(detector.calls)))
            finally:sim.close()
            break


if __name__=='__main__':
    out=Path(sys.argv[1]);rt=h.read(v.RESEARCH/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/'checkout/beliefmapnav_failure_research/scripts'),*filter(None,rt['paths'])]
    import cv2,habitat_sim as hs,magnum as mn,requests
    import probe_semantic_windows as sem,probe_habitat_motion as motion,probe_action_geometry as geo
    from vlfm.vlm import server_wrapper as wire
    v.cv2,v.np,v.hs,v.sem,v.requests,v.wire=cv2,np,hs,sem,requests,wire
    h.np,h.mn,h.geo,h.motion=np,mn,geo,motion
    cv2.setNumThreads(1);collect(out)