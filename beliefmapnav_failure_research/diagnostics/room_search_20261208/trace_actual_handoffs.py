"""Verify real closed-loop detections and aim-point identities from recorded applied actions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys


def parse_log(path):
    prior=0
    packet=[]
    events={}
    for n,line in enumerate(path.read_text(errors="replace").splitlines(),1):
        m=re.fullmatch(r"Step: (\d+) \| Mode: (\S+) \| Action: (\d+)",line.strip())
        if m:
            t=int(m[1])
            events[t]=dict(first_line=prior+1,action_line=n,detection_updates=sum("update the object map" in s or "update the object_map" in s for s in packet),
                           writes=sum("have the target object?  True" in s for s in packet),
                           qwen=[s for s in packet if re.search(r"^answer (nomal|choose):|^Answer:",s,re.I)],
                           invalid_notes=[s for s in packet if "invalid navigation" in s or "ignore the detection" in s],
                           counts=[s for s in packet if "self.navigation_steps:" in s])
            packet=[];prior=n
        else:
            packet.append(line)
    return events


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","arm","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--snapshot",action="store_true")
    a=p.parse_args()
    root,arm,out=a.root.resolve(),a.arm.resolve(),a.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    hist=json.loads((arm/"historical_runtime.json").read_text())["paths"]
    dep=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    sys.path[:]=[str(dep),str(root/"scripts"),str(root/"named_review_20261207/semantic"),*[x for x in hist if x]]
    import cv2
    import numpy as np
    import requests
    import habitat_sim as hs
    from depth_camera_filtering import filter_depth
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff,quaternion_rotate_vector
    from types import SimpleNamespace
    from vlfm.vlm.server_wrapper import image_to_str,str_to_bool_arr
    from probe_action_geometry import checksum,read_csv,episode_geometry,load_dataset
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from probe_aa_selected_point import read_functions
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    from candidate_forks import method
    radius_match=.0002
    def sha(z): return hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
    rows=[json.loads(l) for l in (arm/"fork.jsonl").read_text().splitlines() if l.endswith("}")]
    header=rows[0]; uid=header["uid"]
    acts=[r for r in rows if r.get("event")=="action"]
    assert list(range(len(acts)))==[r["t"] for r in acts]
    terminal=next((r for r in rows if r.get("status")=="natural_terminal"),None)
    if not terminal and not a.snapshot:
        raise ValueError("Worker has not reached ordinary terminal metrics")
    blocks=parse_log(arm/"worker.log")
    assert set(range(len(acts)))<=set(blocks)
    gate=header["gate"]
    marks=[r["t"] for r in acts if blocks[r["t"]]["detection_updates"] or blocks[r["t"]]["qwen"]]
    epochs=[]
    for r in acts:
        if r["mode"]=="navigate" and (not epochs or r["t"]!=epochs[-1]["end"]+1 or np.linalg.norm(np.subtract(r["aim"],epochs[-1]["aim"]))>1e-6):
            epochs.append(dict(start=r["t"],end=r["t"],aim=r["aim"],matches=[]))
        elif r["mode"]=="navigate":
            epochs[-1]["end"]=r["t"]
    row=next(r for r in read_csv(root/"data/episode_master_index.csv") if r["episode_uid"]==uid)
    run,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,groups,_=episode_geometry(row,run)
    goals=[g for g in load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][key] if g["view_points"]]
    views=np.concatenate([g[2] for g in groups])
    specs,camera,tilt=sem.camera_and_actions(hs,flat)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    depthspec=hs.CameraSensorSpec()
    depthspec.uuid,depthspec.sensor_type,depthspec.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depthspec.resolution,depthspec.position,depthspec.orientation,depthspec.hfov=specs[0].resolution,specs[0].position,specs[0].orientation,specs[0].hfov
    cfg.agents[0].sensor_specifications=specs+[depthspec]
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    table=sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt")))
    ids=sem.goal_mapping(eng.semantic_scene,table,goals,ep["object_category"])
    assert ids["aligned"]
    goalids=[r["semantic_id"] for r in ids["goals"]]
    vector,cloudfn,transform=read_functions(dep/"vlfm")
    depcam={k.rsplit(".",1)[-1]:v for k,v in flat.items() if k.startswith("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.")}
    h,w=depcam["height"],depcam["width"]
    focal=w/(2*np.tan(np.radians(depcam["hfov"])/2))
    erosion=flat["habitat_baselines.rl.policy.object_map_erosion_size"]
    sensor=SimpleNamespace(uuid="depth",min_depth_value=depcam["min_depth"],max_depth_value=depcam["max_depth"],normalize_depth=depcam["normalize_depth"])
    offset=method(dep/"vlfm/policy/base_objectnav_policy.py","BaseObjectNavPolicy","too_offset",dict(np=np,cv2=cv2))
    geo=hs.MultiGoalShortestPath();geo.requested_ends=views
    def legal(pos):
        geo.requested_start=pos
        assert eng.pathfinder.find_path(geo)
        return float(geo.geodesic_distance)
    session=requests.Session();session.trust_env=False
    def post(url,query):
        resp=session.post("http://127.0.0.1:"+url,json=query,timeout=(3,50));resp.raise_for_status()
        return resp.json()
    def proposals(raw,threshold):
        return [(np.asarray(b)*[w,h,w,h],v) for b,n,v in zip(raw["boxes"],raw["phrases"],raw["logits"]) if n==ep["object_category"] and v>=threshold]
    events=[]
    trace=[]
    try:
        ag=eng.get_agent(0)
        assert max(check_start(eng,ep))<1e-5
        q0=quaternion_from_coeff(ep["start_rotation"])
        pitch=0.
        for r in acts:
            t=r["t"]; st=ag.get_state();pos=st.position.copy()
            if t>=gate:
                item=dict(t=t,mode=r["mode"],action=r["applied"],aim=r["aim"],pre_legal_m=legal(pos),xy=r["robot_xy"])
                trace.append(item)
            if t in marks:
                obs=eng.get_sensor_observations()
                rgb=obs["rgb"][:,:,:3];lab=obs["semantic"];raw=obs["depth"]
                normalized=HabitatSimDepthSensor.get_observation(sensor,{"depth":raw})
                norm=quaternion_rotate_vector(q0.inverse(),pos-np.asarray(ep["start_position"],dtype=np.float32)).astype(np.float32)
                robot=np.array([-norm[2],-norm[0]])
                assert np.max(np.abs(np.subtract(robot,r["robot_xy"])))<2e-5
                assert sha(rgb)==r["rgb_sha256"] and sha(normalized)==r["depth_sha256"]
                heading=float(HeadingSensor._quat_to_xy_heading(None,st.rotation.inverse()*q0)[0])
                matrix=vector(np.array([*robot,camera["position"][1]]),heading,np.radians(-pitch),0.)
                filtered=filter_depth(normalized[...,0].copy(),blur_type=None)
                filtered[filtered==0]=1.
                meters=filtered*(depcam["max_depth"]-depcam["min_depth"])+depcam["min_depth"]
                enc=image_to_str(rgb,quality=90)
                observed=dict(t=t,rgb_sha=sha(rgb),depth_sha=sha(normalized),source=blocks[t],legal_px={g:int((lab==g).sum()) for g in goalids},proposals=[])
                bs=proposals(post("16684/yolov7",dict(image=enc)),.8)
                family="yolo"
                if not bs:
                    bs=proposals(post("14181/gdino",dict(image=enc,caption=ep["object_category"])),.4);family="dino"
                observed.update(family=family,n=len(bs))
                for box,score in bs:
                    rawmask=post("16683/mobile_sam",dict(image=enc,bbox=box.tolist()))
                    binary=str_to_bool_arr(rawmask["cropped_mask"],lab.shape)
                    mask=binary.astype(bool)
                    gt=np.isin(lab,goalids)
                    intersect=int((mask&gt).sum())
                    valid=cv2.erode(binary*255,None,iterations=erosion)>0
                    im_y,im_x=np.where(valid)
                    global_pts=transform(matrix,cloudfn(meters,valid,focal,focal)) if valid.any() else np.empty((0,3))
                    item=dict(box=box.tolist(),score=score,mask=int(mask.sum()),intersection=intersect,
                              sam_iou=intersect/max(1,int((mask|gt).sum())),precision=intersect/max(1,int(mask.sum())),
                              offset=bool(offset(None,binary)),eroded=int(valid.sum()))
                    if blocks[t]["qwen"] or t in [e["start"] for e in epochs]:
                        contours,_=cv2.findContours(binary,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
                        viz=cv2.drawContours(rgb.copy(),contours,-1,(255,0,0),2)
                        cv2.imwrite(str(out/f"{t}.jpg"),cv2.cvtColor(viz,cv2.COLOR_RGB2BGR))
                    if not item["offset"]:
                        for epoch in epochs:
                            if t>epoch["start"]:continue
                            diff=np.max(np.abs(global_pts[:,:2]-epoch["aim"]),axis=1)
                            for j in np.flatnonzero(diff<=radius_match):
                                y,x=int(im_y[j]),int(im_x[j])
                                epoch["matches"].append(dict(source_t=t,u=x,v=y,id=int(lab[y,x]),category=table.get(int(lab[y,x]),{}).get("category"),
                                                             xyz=global_pts[j].tolist(),depth=float(raw[y,x]),xy_err=float(diff[j])))
                    observed["proposals"].append(item)
                events.append(observed)
            if r["applied"]:
                apply(ag,r["applied"],tilt)
                pitch+=tilt.get(r["applied"],0)
            if t>=gate:
                item=trace[-1];item["motion_m"]=float(np.linalg.norm(ag.get_state().position-pos))
        for epoch in epochs:
            ss=[s for s in trace if epoch["start"]<=s["t"]<=epoch["end"]]
            ds=[float(np.linalg.norm(np.subtract(s["xy"],s["aim"]))) for s in ss]
            epoch.update(start_rho=ds[0],min_rho=min(ds),end_rho=ds[-1],min_rho_t=ss[np.argmin(ds)]["t"],
                         attempts=sum(s["action"]==1 for s in ss),stalled_forward=sum(s["action"]==1 and s["motion_m"]<.01 for s in ss),
                         min_legal_m=min(s["pre_legal_m"] for s in ss),matches_unique_ids=sorted(set(m["id"] for m in epoch["matches"])))
        result=dict(uid=uid,arm=arm.name,steps=len(acts),terminal=terminal,fork_path=str(arm/"fork.jsonl"),fork_sha=checksum(arm/"fork.jsonl"),
                    worker_log_sha=checksum(arm/"worker.log"),script_sha=checksum(Path(__file__)),tolerance_xy_m=radius_match,
                    goals=goalids,epochs=epochs,candidate_frames=events,trace=trace,final_post_legal_m=legal(ag.get_state().position))
        with (out/"lineage.json").open("x") as f:
            json.dump(result,f,allow_nan=False,indent=1)
    finally:
        eng.close()


if __name__=="__main__":
    main()
