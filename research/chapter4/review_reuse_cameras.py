"""Bind the two actual cameras around a first unreviewed cloud write to physical instances."""
import argparse
import csv
import fcntl
import gzip
import json
from pathlib import Path
import time

import cv2
import numpy as np
from near_view_forks import common
from replay_handoff_landmarks import mask_outcome
from source_pair import ROOT,digest,save


def rotation(q):
    w,x,y,z=np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def transfer(a,b):
    fx=320/np.tan(np.deg2rad(79/2))
    z=a["depth"];m=a["mask"]
    good=m & np.isfinite(z) & (z>.5) & (z<5.)
    y,x=np.where(good)
    if not len(y):return dict(sample=0,inside_frame=0,inside_target=0,consistent_surface=0,proportion=None)
    indices=np.linspace(0,len(x)-1,min(1024,len(x)),dtype=int)
    y,x=y[indices],x[indices];d=z[y,x]
    # Habitat optical axis is local -Z, image-right +X, image-down -Y.
    local=np.stack([(x-320)*d/fx,(240-y)*d/fx,-d],axis=1)
    world=local@rotation(a["rotation"]).T+a["position"]
    new=(world-b["position"])@rotation(b["rotation"])
    dz=-new[:,2]
    u=np.rint(320+fx*new[:,0]/np.maximum(dz,1e-6)).astype(int)
    v=np.rint(240-fx*new[:,1]/np.maximum(dz,1e-6)).astype(int)
    inside=(dz>.5)&(dz<5)&(u>=0)&(v>=0)&(u<640)&(v<480)
    u=np.clip(u,0,639);v=np.clip(v,0,479)
    hit=inside&b["mask"][v,u]
    depth=b["depth"][v,u]
    surface=hit&(depth>.5)&(depth<5.)&(np.abs(depth-dz)<=np.maximum(.10,.03*dz))
    return dict(sample=len(u),inside_frame=int(inside.sum()),inside_target=int(hit.sum()),
                consistent_surface=int(surface.sum()),proportion=float(surface.mean()))


def acquire(case,row,seq,folder,modules,gpu):
    lib,detector,native=modules;h,v=lib.h,lib.v
    ts=[case["source"]["t"],case["following"]["t"]]
    wanted={0,*(max(0,min(len(seq)-1,t+j)) for t in ts for j in (-1,0,1))}
    engine,ep,groups,camera,tilt,table,mapping=lib.setup(row,gpu)
    folder.mkdir(exist_ok=True,parents=True)
    try:
        agent=engine.get_agent(0);v.set_start(agent,ep)
        dist=h.geo.distance_query(v.hs,engine.pathfinder,np.concatenate([g[2] for g in groups]))
        frames={};pitch=0
        for t,s in enumerate(seq):
            st=agent.get_state()
            d=dist(st.position)
            if t in wanted:
                raw=engine.get_sensor_observations();cam=st.sensor_states["rgb"]
                frames[t]=dict(rgb=v.rgb_only(raw).copy(),depth=raw["depth"].copy(),semantic=raw["semantic"].copy(),
                    camera_position=cam.position.tolist(),camera_rotation=v.sem.q_wxyz(cam.rotation),
                    rotation=v.sem.q_wxyz(cam.rotation),position=cam.position.copy(),pitch=pitch,geodesic=d)
            h.actuate(agent,s["action"],tilt)
            pitch+=tilt.get(s["action"],0)
        final=dist(agent.get_state().position)
        real=json.loads(row["metrics_json"])
        result=dict(uid=case["uid"],row_sha256=row["dataset_row_sha256"],scene=case["scene"],
            row_index=int(case["uid"].rsplit(":",1)[1]),category=row["target_category"],original_success=case["success"],
            complete_inventory=mapping["aligned"],source=case["source"],following=case["following"],
            legal_ids=[g["semantic_id"] for g in mapping["goals"] if not g["reasons"]],branches={})
        checks=[(final,real["distance_to_goal"]),(d,real["distance_to_goal"]+real["distance_to_goal_reward"])]
        checks.extend((frames[t]["geodesic"],seq[t]["distance_m"]) for t in ts)
        result["distance_checks"]=checks
        if any(x is None or y is None or abs(x-y)>.01 for x,y in checks):return dict(result,status="unbound_distance")
        binding=h.image_binding(camera,{t:Path(row["image_dir"])/f"{t}.jpg" for t in wanted},frames)
        result["binding"]={str(t):binding[t] for t in ts}
        if any(binding[t]["binding"]=="unbound" for t in ts):return dict(result,status="unbound_source_or_followup_image")
        for name,t in zip(("original_review","unreviewed_write"),ts):
            f=frames[t];rgb=f["rgb"];enc,boxes=detector.target_boxes(rgb,row["target_category"])
            high=[b for b in boxes if b["confidence"]>=.8]
            detections=[]
            if len(high)==1:
                box=high[0];m=detector.mask(enc,box,rgb.shape[:2]).astype(bool)
                f["mask"]=m
                info=mask_outcome(f,m,result["legal_ids"],table,native,row["target_category"],f["pitch"]==0)
                detections.append(dict(**box,**info))
                if not cv2.imwrite(str(folder/(name+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):raise IOError(name)
                np.savez_compressed(folder/(name+".npz"),predicted_mask=m,depth=f["depth"])
            result["branches"][name]=dict(t=t,pitch=f["pitch"],strong_box_count=len(high),raw_target_boxes=boxes,
                achieved=True,commands=[],rgb_sha256=v.sha(rgb.tobytes()),depth_sha256=v.sha(f["depth"].tobytes()),
                detections=detections,position=f["camera_position"],rotation=f["rotation"])
        if not all("mask" in frames[t] for t in ts):return dict(result,status="nonunique_or_absent_strong_yolo")
        f,g=(frames[t] for t in ts)
        result["spatial_support"]=dict(forward=transfer(f,g),reverse=transfer(g,f),
            displacement_m=float(np.linalg.norm(f["position"]-g["position"])),same_rgb=bool(np.array_equal(f["rgb"],g["rgb"])))
        return dict(result,status="bound_pair")
    finally:engine.close()


def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    g=(a.out/"worker.lock").open("a");fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads(a.registration.read_text())
    spec=a.out/"design.json"
    design=dict(registered=digest(a.registration),code=digest(Path(__file__)),n=len(plan["rows"]),
        endpoints="Reconstruct every original source and subsequent unreviewed cloud using native action and pitch. One reproduced strong YOLO proposal is required for instance-addressable mask attribution. Ambiguous, unbound and absent cases retained.",
        association="Bidirectional real-RGB-D reprojection of up to 1024 measured points per original mask (strictly inside sensor range). A point must lie in the new mask and agree in depth within max(.10m,.03*z). Uses observed camera poses only; keep support in both directions and missing depths. Original physical GT used only for evaluation, never for action selection.")
    if not spec.exists():save(spec,design)
    if json.loads(spec.read_text())!=design:raise ValueError("Changed registered sample")
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:master={q["episode_uid"]:q for q in csv.DictReader(f)}
    ids={q["uid"] for q in plan["rows"]}
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seq={q["episode_uid"]:q["rows"] for q in map(json.loads,f) if q["episode_uid"] in ids}
    modules=common(a)
    for i,q in enumerate(plan["rows"]):
        uid=q["uid"];path=a.out/f"{i:03d}_{uid.replace(':','_')}.json"
        if path.exists():continue
        while True:
            if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                time.sleep(5);continue
            with a.renderer_lock.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                z=acquire(q,master[uid],seq[uid],a.out/uid.replace(":","_"),modules,a.gpu)
            break
        save(path,z);print(uid,z["status"],flush=True)
    save(a.out/"complete.json",dict(n=len(plan["rows"]),design=digest(spec)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("registration","library","renderer_lock","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
