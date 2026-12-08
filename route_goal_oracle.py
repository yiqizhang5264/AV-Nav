"""After seeing the lawful instance on the alternative route, test privileged final approach in-budget."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import habitat_sim as hs
import numpy as np
import heapq
import itertools
import math

from room_route_oracle import digest, geodesic


def plan(ag,pf,views,radius,budget):
    """Bounded search over legal native actions; ground truth is used only in this oracle."""
    start=ag.get_state()
    tie=itertools.count()
    queue=[]
    best={}
    distances={}
    visited=0
    def push(st,path):
        q=st.rotation
        heading=int(round(12*(2*math.atan2(q.y,q.w))/(2*math.pi)))%12
        key=(heading,*np.rint(st.position/.025).astype(int))
        if len(path)>=best.get(key,10**7):
            return
        best[key]=len(path)
        place=tuple(st.position)
        if place not in distances:
            distances[place]=geodesic(pf,st.position,views)
        d=distances[place]
        if d is None or max(0,d-radius)>.25*(budget-len(path))+.001:
            return
        heapq.heappush(queue,(len(path)+1.4*max(0,d-radius)/.25,next(tie),st,path,d))
    push(start,[])
    try:
        while queue and visited<18000:
            _,_,state,actions,d=heapq.heappop(queue)
            visited+=1
            if d<radius:
                return actions,visited
            if len(actions)>=budget:
                continue
            for action in (1,2,3):
                if actions and {actions[-1],action}=={2,3}:
                    continue
                ag.set_state(state,reset_sensors=False)
                ag.act(action)
                new=ag.get_state()
                if action==1 and np.linalg.norm(new.position-state.position)<.001:
                    continue
                push(new,actions+[action])
        return None,visited
    finally:
        ag.set_state(start,reset_sensors=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("root","routes","detections","out"):
        p.add_argument(x,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    sys.path.insert(0,str(a.root/"scripts"))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    from verify_full_opportunities import path_efficiency
    with (a.root/"data/episode_master_index.csv").open() as f:
        index={r["episode_uid"]:r for r in csv.DictReader(f)}
    dets=[json.loads(line) for line in a.detections.read_text().splitlines()]
    report=[]
    for f in sorted(a.routes.glob("p*.json")):
        ref=json.loads(f.read_text())
        uid,t=ref["uid"],ref["t"]
        orig=geo.read_actions(index[uid])
        run,flat,_=run_config(Path(index[uid]["provenance_path"]).with_name("stderr.log"))
        ep,mesh,key,groups,_=geo.episode_geometry(index[uid],run)
        views=np.concatenate([g[2] for g in groups])
        radial=float(flat["habitat.task.measurements.success.success_distance"])
        lo=int(ref["arms"]["alternative"]["first_positive"])
        det=next((d for d in dets if d["uid"]==uid and d["final_boxes"]>0),None)
        onsets=[("first_semantic_pixel",lo)]
        if det:
            onsets.append(("first_retained_detector_box",det["t"]-t))
        for role,k in onsets:
            step=ref["arms"]["alternative"]["steps"][k]
            target,=map(int,step["instance_px"])
            own,=[x[2] for x in groups if int(x[1])==target]
            specs,cam,tilt=sem.camera_and_actions(hs,flat)
            cfg,_=motion.create_config(hs,index[uid],ep,mesh,run,flat)
            cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
            cfg.sim_cfg.gpu_device_id=0
            dep=hs.CameraSensorSpec()
            dep.uuid,dep.sensor_type,dep.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
            dep.resolution,dep.position,dep.orientation,dep.hfov=specs[0].resolution,specs[0].position,specs[0].orientation,specs[0].hfov
            cfg.agents[0].sensor_specifications=specs+[dep]
            eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
            try:
                ag=eng.get_agent(0)
                assert max(check_start(eng,ep))<1e-5
                pos=ag.get_state().position.copy()
                initial=geodesic(eng.pathfinder,pos,views)
                length=0.
                prefix=orig[:t]+[s["action"] for s in ref["arms"]["alternative"]["steps"][:k]]
                for cmd in prefix:
                    apply(ag,cmd,tilt)
                    after=ag.get_state().position.copy()
                    length+=float(np.linalg.norm(after-pos))
                    pos=after
                assert np.linalg.norm(pos-step["xyz"])<1e-5
                obs=eng.get_sensor_observations()
                rgb=obs["rgb"][:,:,:3]
                expected=cv2.cvtColor(cv2.imread(str(a.routes/"positive_frames"/step["image"])),cv2.COLOR_BGR2RGB)
                assert np.array_equal(rgb,expected) and np.sum(obs["semantic"]==target)==step["pixels"]
                distances=[geodesic(eng.pathfinder,pos,[vp]) for vp in own]
                vp=own[np.argmin([d if d is not None else np.inf for d in distances])]
                start_distance=geodesic(eng.pathfinder,pos,views)
                cmds=[]
                trace=[pos.tolist()]
                at=role=="first_retained_detector_box"
                if at:
                    state=ag.get_state(); b=state.rotation
                    path=a.out/f"{uid.replace(':','_')}_{t+k}.npz"
                    np.savez_compressed(path,rgb=rgb,labels=obs["semantic"],depth=obs["depth"],
                                       body=pos,start_position=ep["start_position"],start_rotation=ep["start_rotation"],
                                       body_rotation_xyzw=[b.x,b.y,b.z,b.w],pitch=sum(tilt.get(cmd,0) for cmd in prefix))
                # Always reserve the last action for a STOP. When no feasible stopping pose
                # can be reached, this still yields a defined outcome under the same budget.
                remaining=len(orig)-len(prefix)
                proposed,explored=plan(ag,eng.pathfinder,own,radial,remaining-1)
                for cmd in (proposed if proposed is not None else [])+[0]:
                    cmds.append(cmd)
                    if cmd==0:
                        break
                    apply(ag,cmd,tilt)
                    after=ag.get_state().position.copy()
                    trace.append(after.tolist())
                    length+=float(np.linalg.norm(after-pos))
                    pos=after
                distance=geodesic(eng.pathfinder,pos,views)
                success=int(cmds[-1]==0 and distance<radial)
                report.append(dict(uid=uid,role=role,t=t+k,remaining=remaining,lawful_instance=target,
                    own_viewpoints=len(own),nearest_own_viewpoint=vp.tolist(),first_distance_m=start_distance,
                    threshold_m=radial,planner_states=explored,plan_found=proposed is not None,
                    source_png_sha=geo.checksum(a.routes/"positive_frames"/step["image"]),
                    rgb_equal=True,steps=len(prefix)+len(cmds),oracle_actions=cmds,success=success,
                    episode_path_length_m=length,final_distance_m=distance,spl=path_efficiency(initial,distance,length,success)["spl"],
                    prefix_actions_sha=digest(np.asarray(prefix,np.uint8)),oracle_xyz=trace))
            finally:
                eng.close()
    (a.out/"goals.json").write_text(json.dumps(report,indent=1,allow_nan=False))
    print([(r["uid"],r["role"],r["remaining"],r["steps"],r["success"],r["spl"]) for r in report])


if __name__=="__main__":
    main()
