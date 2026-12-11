"""Replay every ordinary-exploration detection and the following six original actions on a sealed scene sample."""
import argparse
import csv
import fcntl
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import historical_explore_views as h
import source_views as v


REGISTRATION = "8b8d53e06ab0d99f797701bb563f4a759d0fb78a9ec9f1dc87a9a4ee9684d78a"
INDEPENDENT = "3da4577909f1f88e3bdc06aec5038af038b3182da6c27a8273311ea5e6e74934"
PROTOCOL = dict(
    source="All pre-action native explore modes, regardless of goal state. Retain episodes with no explore or cue.",
    risk="Episodes at time t with mode explore; report navigated/stopped transitions and right-censored windows.",
    measurements="All explore observations and all available pre-action observations in the next 1,3,6 real actions.",
    hit="A strong proposal has YOLO confidence >= .8 and an IoU >= .5 between its deployed SAM mask and the same official semantic instance. Record recurrence at any confidence separately.",
    binding="Independent original action hash, per-step full body and pitch, terminal distances, original archived JPEG. All included photos compare against every included different pose in that episode. Exact masked L1 for plausible competitors after a mathematically conservative block-mean lower bound.",
    fork="At most one/episode. After exiting the first audited ordinary prefix (earliest contiguous segment truncated at 24 actions), select the earliest ordinary, bound, horizontal camera with a new RGB not seen in that first prefix, deployed top target detection below .8, and measurable mask depth. No semantic selection. Compare pre-existing +/-60deg and direct 25cm plans with the original actions of the same cost.",
    comparator="Stay, original actions 1,3,6 and original at each reached branch cost, direct and two sides. Route may change behavior or terminate. No continuation policy or Qwen is simulated.",
    inference_cache="Identical RGB bytes in the same episode and target class imply identical YOLO/SAM input. Store shape/domain/semantic hashes and recompute target metrics from the actual semantic observation. Retain duplicate historical action/time records.",
    conditional="This sample has 20 scenes including one independent-version-audit overlap. Also report the 19 remaining scenes. Strict positive IDs may be recognized in a partial legal inventory; otherwise marks remain unknown.")


def block_means(im):
    return im.reshape(15,16,20,16,3).mean(axis=(1,3),dtype=np.float32)


def panel_bind(frames):
    steps=list(frames); bank=np.stack([block_means(frames[t]["small"]) for t in steps])
    for ix,t in enumerate(steps):
        f=frames[t]; ref,valid=f.pop("ref"),f.pop("valid")
        err=v.sem.errors(ref,f["small"],valid)
        if err["mae"] is None:
            f["binding"]=dict(state="unbound",mae=None,p95=None,accepted_distractors=[],candidate_count=0)
            continue
        tile=valid.reshape(15,16,20,16).all(axis=(1,3))
        delta=np.abs(bank-block_means(ref))
        lower=(delta*tile[None,:,:,None]).sum(axis=(1,2,3))*(256./(3*max(1,int(valid.sum()))))
        threshold=err["mae"]+v.sem.GATES["min_wrong_frame_margin"]
        plausible=np.flatnonzero(lower<threshold+.001).tolist()
        near=[]
        for j in plausible:
            if ix==j:continue
            other=frames[steps[j]]
            distance=float(np.mean(v.cv2.mean(v.cv2.absdiff(ref,other["small"]),mask=valid.astype(np.uint8))[:3]))
            if distance<threshold:near.append(steps[j])
        pose=f["camera"];q=np.asarray(pose["q"])
        def equal(u):
            alt=frames[u]["camera"];zz=np.asarray(alt["q"])
            cosine=min(1.0,abs(float(np.dot(q,zz)/(np.linalg.norm(q)*np.linalg.norm(zz)))))
            return np.linalg.norm(np.subtract(pose["xyz"],alt["xyz"]))<=.01 and cosine>=np.cos(np.deg2rad(.05)/2)
        absolute=(err["mae"]<=5 and err["p95"]<=15 and f["valid_fraction"]>=.75)
        state="unbound"
        if absolute and len(steps)>=2 and all(equal(i) for i in near):
            state="equivalent" if near else "unique"
        f["binding"]=dict(state=state,mae=err["mae"],p95=err["p95"],accepted_distractors=near,
                          candidate_count=len(plausible)-1)
    for f in frames.values():f.pop("small")


class Detector:
    def __init__(self,service,category,repeated):
        self.service=service;self.category=category;self.repeated=repeated
        self.cache={};self.calls=Counter()

    def observe(self,rgb,labels,legal,table):
        key=v.sha(rgb.tobytes())
        self.calls["measurements"]+=1
        if key in self.cache:
            self.calls["yolo_saved"]+=1
            boxes,packed=self.cache[key]
            self.calls["sam_saved"]+=len(boxes)
            masks=[np.unpackbits(bits,count=labels.size).reshape(labels.shape).astype(bool) for bits in packed]
        else:
            enc,boxes=self.service.target_boxes(rgb,self.category)
            self.calls["yolo_actual"]+=1
            masks=[self.service.mask(enc,b,labels.shape) for b in boxes]
            self.calls["sam_actual"]+=len(boxes)
            if key in self.repeated:
                self.cache[key]=(boxes,[np.packbits(m,axis=None) for m in masks])
        detections=[]
        for box,mask in zip(boxes,masks):
            gt=v.offline_metrics(labels,mask,legal)
            hist=Counter(map(int,labels[mask].tolist()))
            size=int(mask.sum())
            for z in gt:
                z["intersection"]=hist[z["instance"]]
                z["purity"]=z["intersection"]/max(1,size)
            detections.append(dict(**box,mask_pixels=size,legal=gt,source_instances=[
                dict(id=i,count=k,raw=table.get(i,{}).get("category")) for i,k in hist.most_common()]))
        return detections,(masks[0] if masks else None)


def setup(row,gpu):
    settings=h.geo.settings(Path(row["provenance_path"]).with_name("stderr.log"))
    flat,_=h.geo.extract_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,groups,_=h.geo.episode_geometry(row,settings)
    data=h.geo.load_dataset(Path(row["dataset_file"]))[0]
    table=v.sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt")))
    sensors,cam,tilt=v.sem.camera_and_actions(v.hs,flat)
    cfg,_=h.motion.create_config(v.hs,row,ep,mesh,settings,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=gpu
    d=v.hs.CameraSensorSpec();d.uuid="depth";d.sensor_type=v.hs.SensorType.DEPTH
    s=sensors[0];d.sensor_subtype=s.sensor_subtype;d.resolution=s.resolution
    d.position=s.position;d.orientation=s.orientation;d.hfov=s.hfov
    cfg.agents[0].sensor_specifications=[*sensors,d]
    engine=v.hs.Simulator(v.hs.Configuration(cfg.sim_cfg,cfg.agents))
    target=v.sem.goal_mapping(engine.semantic_scene,table,[g for g in data["goals_by_category"][key] if g.get("view_points")],row["target_category"])
    return engine,ep,groups,cam,tilt,table,target


def verify_poses(row,engine,ep,seq,cam,tilt,group,ref,wanted):
    agent=engine.get_agent(0);v.set_start(agent,ep)
    records=Path(ref["poses_jsonl"]);images=Path(ref["image_frame_manifest"])
    if h.sha(records)!=ref["poses_sha256"] or h.sha(images)!=ref["image_manifest_sha256"]:
        raise ValueError("Independent sealed pose/image manifests changed")
    gold=[json.loads(s) for s in records.read_bytes().splitlines()]
    if len(seq)!=len(gold) or v.sha(bytes(c for _,c in seq))!=ref["action_bytes_sha256"]:
        raise ValueError("Historical action sequence mismatch")
    photos=[json.loads(s) for s in images.read_bytes().splitlines()]
    frames={};xyz=[];err_xyz=err_q=0.;pitch=0
    for t,(_,cmd) in enumerate(seq):
        st=agent.get_state();xyz.append(st.position.copy());r=gold[t]
        q=np.array(v.sem.q_wxyz(st.rotation));other=np.roll(r["rotation_xyzw"],1)
        cosine=min(1.,abs(float(np.dot(q,other)/(np.linalg.norm(q)*np.linalg.norm(other)))))
        err_q=max(err_q,float(np.rad2deg(2*np.arccos(cosine))))
        err_xyz=max(err_xyz,float(np.linalg.norm(xyz[-1]-r["xyz"])))
        if pitch!=r["camera_tilt_degrees_from_source_actions"]:raise ValueError("Pitch differs from independent replay")
        if t in wanted:
            orig,_,valid,meta=v.sem.archived_panel(v.cv2,Path(row["image_dir"])/(str(t)+".jpg"),cam)
            if meta["sha256"]!=photos[t]["sha256"]:raise ValueError("Historical image SHA mismatch")
            raw=engine.get_sensor_observations();image=v.rgb_only(raw)
            small=v.cv2.resize(v.cv2.resize(image,tuple(meta["source_panel_size"])),v.sem.COMPARE_SIZE,interpolation=v.cv2.INTER_AREA)
            sr=st.sensor_states["rgb"]
            frames[t]=dict(ref=orig,small=small,valid=valid,rgb_sha=v.sha(image.tobytes()),depth_sha=v.sha(raw["depth"].tobytes()),
                           sem_sha=v.sha(raw["semantic"].tobytes()),jpeg_sha=meta["sha256"],valid_fraction=meta["used_fraction_below_title"],
                           camera=dict(xyz=sr.position.tolist(),q=v.sem.q_wxyz(sr.rotation),pitch=pitch))
        h.actuate(agent,cmd,tilt);pitch+=tilt.get(cmd,0)
    xyz.append(agent.get_state().position.copy())
    dist=h.geo.distance_query(v.hs,engine.pathfinder,np.concatenate([g[2] for g in group]))
    metrics=json.loads(row["metrics_json"]);base=float(metrics["distance_to_goal"])
    expected=[base+float(metrics["distance_to_goal_reward"]),base]
    measured=[dist(x) for x in xyz[-2:]]
    ok=err_xyz<=.01 and err_q<=.05 and all(x is not None and abs(x-y)<=.01 for x,y in zip(measured,expected))
    ok=ok and bool(metrics["traveled_stairs"])==(float(np.ptp(np.array(xyz)[:,1]))>.9)
    if not ok:raise ValueError("Geometric pose/terminal agreement failed")
    panel_bind(frames)
    return frames,dict(max_xyz=err_xyz,max_angle_deg=err_q,terminal_m=measured)


def forks(engine,ep,now,record,seq,tilt,detector,legal,table):
    out={}
    for key,commands in record["plans"].items():
        agent=engine.get_agent(0);v.set_start(agent,ep)
        for _,cmd in seq[:now]:h.actuate(agent,cmd,tilt)
        if v.sha(v.rgb_only(engine.get_sensor_observations()).tobytes())!=record["source_rgb_sha"]:
            raise ValueError("Physical fork has different source")
        path=[]
        for cmd in commands:
            before=agent.get_state().position.copy();collision=h.actuate(agent,cmd,tilt)
            st=agent.get_state();raw=engine.get_sensor_observations();rgb=v.rgb_only(raw)
            moved=float(np.linalg.norm(st.position-before))
            det,_=detector.observe(rgb,raw["semantic"],legal,table)
            cc=st.sensor_states["rgb"]
            path.append(dict(action=cmd,moved_m=moved,achieved=(cmd!=1 or abs(moved-.25)<.02),collision=collision,
                             rgb_sha=v.sha(rgb.tobytes()),camera=dict(xyz=cc.position.tolist(),q=v.sem.q_wxyz(cc.rotation)),detections=det))
        out[key]=path
    return out


def trial(row,ind,out,service,gpu):
    seq=h.mode_actions(row);ordinary=[t for t,(m,_) in enumerate(seq) if m=="explore"]
    result=dict(uid=row["episode_uid"],category=row["target_category"],actions=seq,explore=ordinary)
    if not ordinary:return dict(**result,status="no_ordinary_explore")
    wanted={k for t in ordinary for k in range(t,min(t+7,len(seq)))}
    first=ordinary[0];hi=first
    while hi<len(seq) and seq[hi][0]=="explore" and hi<first+24:hi+=1
    engine,ep,groups,cam,tilt,table,target=setup(row,gpu)
    try:
        frames,integrity=verify_poses(row,engine,ep,seq,cam,tilt,groups,ind,wanted)
        legal=[x["semantic_id"] for x in target["goals"] if not x["reasons"]]
        full=target["aligned"]
        earlier={frames[t]["rgb_sha"] for t in range(first,hi)}
        repeats=Counter(x["rgb_sha"] for x in frames.values())
        detector=Detector(service,row["target_category"],{k for k,n in repeats.items() if n>1})
        result.update(integrity=integrity,goal_map=dict(complete=full,legal=legal,
                      unresolved=[x for x in target["goals"] if x["reasons"]]),observations={},branch=None)
        v.set_start(engine.get_agent(0),ep);agent=engine.get_agent(0)
        for t,(mode,action) in enumerate(seq):
            if t in frames:
                f=frames[t];item=dict(**f,mode=mode,action=action)
                if f["binding"]["state"]!="unbound":
                    raw=engine.get_sensor_observations();rgb=v.rgb_only(raw)
                    if (v.sha(rgb.tobytes()),v.sha(raw["depth"].tobytes()),v.sha(raw["semantic"].tobytes()))!=(f["rgb_sha"],f["depth_sha"],f["sem_sha"]):
                        raise ValueError("RGB/depth/instance hash mismatch on inference pass")
                    det,mask=detector.observe(rgb,raw["semantic"],legal,table);item["detections"]=det
                    if det:
                        role,sid,frac=h.source_class(det,legal,row["target_category"],table,full)
                        item.update(top_role=role,top_sid=sid,raw_category_nonlegal_fraction=frac)
                    eligible=(result["branch"] is None and mode=="explore" and t>=hi and f["rgb_sha"] not in earlier and
                              f["camera"]["pitch"]==0 and det and det[0]["confidence"]<.8)
                    if eligible:
                        plans=h.desired_controls(raw["depth"],mask)
                        if plans:
                            record=dict(uid=row["episode_uid"],t=t,source_rgb_sha=f["rgb_sha"],source_mask_sha=v.sha(mask.tobytes()),plans=plans)
                            v.dump(out/"pre_forks.json",record);v.snapshot(out,"source",rgb,raw["depth"],mask)
                            result["branch"]=record
                result["observations"][t]=item
            h.actuate(agent,action,tilt)
        result["ordinary_service_counts"]=dict(detector.calls)
        if result["branch"]:
            record=result["branch"]
            result["branch_trace"]=forks(engine,ep,record["t"],record,seq,tilt,detector,legal,table)
        result["total_service_counts"]=dict(detector.calls)
        return dict(**result,status="complete")
    finally:
        engine.close()


def run(a):
    if h.sha(a.registration)!=REGISTRATION or h.sha(a.independent)!=INDEPENDENT:raise ValueError("Historical selection changed")
    seal=h.read(a.registration);ref=h.read(a.independent)
    if h.sha(a.master)!=seal["master_sha256"]:raise ValueError("Master changed")
    rows={r["episode_uid"]:r for r in csv.DictReader(a.master.open(encoding="utf-8-sig"))}
    ref={r["uid"]:r for r in ref["entries"]};uids=[r["uid"] for r in seal["chosen"]]
    select=uids[a.offset:a.offset+a.count];a.out.mkdir(parents=False);service=v.Services(a)
    v.dump(a.out/"protocol.json",dict(registered=REGISTRATION,source_bind=INDEPENDENT,script=h.sha(Path(__file__)),uids=select,rules=PROTOCOL))
    for uid in select:
        dest=a.out/uid.replace(":","_");dest.mkdir()
        while True:
            if a.renderer_lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:time.sleep(5);continue
            with a.renderer_lock.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if a.renderer_lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:continue
                entry=trial(rows[uid],ref[uid],dest,service,a.gpu)
            break
        v.dump(dest/"trajectory.json",entry);print(uid,entry["status"],len(entry.get("observations",{})),flush=True)
    v.dump(a.out/"complete.json",dict(total=len(select)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("registration","independent","master","out","renderer-lock"):p.add_argument("--"+k,type=Path,required=True)
    for k,default in (("offset",0),("count",20),("gpu",2),("yolo-port",17661),("sam-port",17662)):
        p.add_argument("--"+k,type=int,default=default)
    a=p.parse_args()
    rt=h.read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,rt["paths"])]
    import cv2, habitat_sim as hs, magnum as mn, requests
    import probe_semantic_windows as sem, probe_habitat_motion as motion, probe_action_geometry as geo
    from vlfm.vlm import server_wrapper as wire
    v.cv2,v.np,v.hs,v.sem,v.requests,v.wire=cv2,np,hs,sem,requests,wire
    h.np,h.mn,h.geo,h.motion=np,mn,geo,motion
    cv2.setNumThreads(1);run(a)
