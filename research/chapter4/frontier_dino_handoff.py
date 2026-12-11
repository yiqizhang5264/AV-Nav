"""Follow the corrected endpoint detector evidence through the deployer's real native object-cloud admission."""
import csv
import fcntl
from pathlib import Path
import sys
import time

import numpy as np
import historical_longitudinal as history
import historical_explore_views as h
import frontier_arrival_cameras as ac
import source_views as v


RUNS=ac.RUNS
LIB=RUNS/'worktrees/ch4-3b0e5d4/research/chapter4'
ORIGINAL=RUNS/'ch4_historical_frontier_arrival_cameras01'
CHECK=RUNS/'ch4_historical_frontier_arrival_dino_validation01/complete.json'


def run(out):
    if h.sha(LIB/'replay_handoff_landmarks.py')!='cb9064f854c6371412bc276f266516912e3fb9328dbc9bd8624cb598da828939':raise ValueError('Native admission replay library changed')
    out.mkdir(exist_ok=False)
    v.dump(out/'protocol.json',dict(source=h.sha(CHECK),code=h.sha(Path(__file__)),native_analysis=h.sha(LIB/'replay_handoff_landmarks.py'),
          enrollment='Every nonempty corrected fallback mask remeasured in previous audit. Actual native update/clear/goal lookup on an initially empty map, original outer-offset rule, and separately ablate only the 1m gate. Native random sampler seeds 0/1/2, no full policy effects asserted.',
          stop='Compute current body distance to the nearest legal HM3D viewpoint using native navmesh and compare to the actual success_distance 0.1 in original Hydra configuration. No new action and no claim of STOP.'))
    sys.path.insert(0,str(LIB))
    import replay_handoff_landmarks as handoff
    funcs=handoff.native_methods()
    rows={q['episode_uid']:q for q in csv.DictReader(ac.MASTER.open(encoding='utf-8-sig'))}
    cases={(c['uid'],c['t']):c for c in h.read(ORIGINAL/'design.json')['cases']}
    results=[]
    for e in h.read(CHECK)['cases']:
        if not e.get('rgb_path'):continue
        loc=e['case']['locations'][0];uid,t=loc['uid'],loc['t'];c=cases[uid,t];row=rows[uid]
        source=h.read(ORIGINAL/(uid.replace(':','_')+'_'+str(t))/'paired.json')
        origin={'actual':source['source'],'map_end':(source['turned'] or [source['source']])[-1],
                'ordinary_end':(source['route'] or [source['source']])[-1]}[loc['role']]
        complete=False
        while not complete:
            if ac.LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(2)<6144:time.sleep(5);continue
            with ac.LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if ac.LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(2)<6144:continue
                sim,ep,group,_,tilt,table,goals=history.setup(row,2)
                try:
                    seq=h.mode_actions(row);agent=sim.get_agent(0);v.set_start(agent,ep);cmd=[k for _,k in seq[:t]]
                    if loc['role']=='map_end':cmd+=c['turns']
                    if loc['role']=='ordinary_end':cmd+= [k for _,k in seq[t:t+len(c['turns'])]]
                    for k in cmd:h.actuate(agent,k,tilt)
                    raw=sim.get_sensor_observations();rgb=v.rgb_only(raw)
                    if any(v.sha(im.tobytes())!=origin[key] for key,im in [('rgb_sha',rgb),('depth_sha',raw['depth']),('sem_sha',raw['semantic'])]):raise ValueError('Actual camera drift')
                    ids=[x['semantic_id'] for x in goals['goals'] if not x['reasons']]
                    distance=h.geo.distance_query(v.hs,sim.pathfinder,np.concatenate([g[2] for g in group]))
                    d=distance(agent.get_state().position);pitch=sum(tilt.get(k,0) for k in cmd)
                    for arm,bs in e['arms'].items():
                        for box in bs:
                            mask=(v.cv2.imread(box['sam_path'],v.cv2.IMREAD_GRAYSCALE)>0).astype('uint8')
                            if v.sha(mask.tobytes())!=box['sam_sha']:raise ValueError('Actual SAM drift')
                            response=handoff.mask_outcome(raw,mask,ids,table,funcs,row['target_category'],pitch==0)
                            results.append(dict(uid=uid,t=t,role=loc['role'],arm=arm,target=row['target_category'],initial_camera_pitch=pitch,
                                         range_to_nearest_legal_viewpoint_m=d,in_stop_region=d is not None and d<.1,proposal=box['confidence'],
                                         matched=box['matched'],qwen=box['qwen'],admission=response))
                    complete=True
                finally:sim.close()
    v.dump(out/'complete.json',dict(registered=h.sha(out/'protocol.json'),rows=results))


if __name__=='__main__':
    out=Path(sys.argv[1]);rt=h.read(v.RESEARCH/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/'checkout/beliefmapnav_failure_research/scripts'),*filter(None,rt['paths'])]
    import cv2,habitat_sim as hs,magnum as mn,requests
    import probe_semantic_windows as sem,probe_habitat_motion as motion,probe_action_geometry as geo
    from vlfm.vlm import server_wrapper as wire
    v.cv2,v.np,v.hs,v.sem,v.requests,v.wire=cv2,np,hs,sem,requests,wire
    h.np,h.mn,h.geo,h.motion=np,mn,geo,motion
    cv2.setNumThreads(1);run(out)