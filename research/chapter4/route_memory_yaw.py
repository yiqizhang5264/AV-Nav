"""Select short body turns from real past target masks; seal the choices before measuring their views."""
import argparse
from collections import Counter
import csv
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from near_view_forks import common
from review_reuse_cameras import rotation
from route_visibility_envelope import detect, snapshot
from source_pair import ROOT, digest, save


def contour(raw, obs, boxes, enc, detector, v, t):
    if not boxes:
        return None
    mask=detector.mask(enc,boxes[0],raw["depth"].shape).astype(bool)
    good=mask & np.isfinite(raw["depth"]) & (raw["depth"]>.5) & (raw["depth"]<5.)
    y,x=np.where(good)
    z=raw["depth"][y,x]
    if len(x)<24:
        return None
    ix=np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int)
    z=z[ix]
    f=320/np.tan(np.deg2rad(79/2))
    optical=np.stack(((x[ix]-320)*z/f,(240-y[ix])*z/f,-z),axis=1)
    mat=rotation(v.sem.q_wxyz(obs.rotation))
    measured=optical@mat.T+obs.position
    med=np.median(measured,axis=0)
    anchor=measured[np.argmin(np.linalg.norm(measured-med,axis=1))]
    return dict(t=t,world=anchor.tolist(),score=boxes[0]["confidence"],support=len(x)/max(1,int(mask.sum())),
                eye=obs.position.tolist(),heading=math.degrees(math.atan2(-mat[0,2],-mat[2,2])),
                mask_sha=v.sha(mask.astype(np.uint8).tobytes()))


def choices(cues, eye, quat, cap):
    # Project to the horizontal body frame, keeping the actual camera pitch fixed.
    r=rotation(quat)
    forward=-r[:,2][[0,2]]
    right=r[:,0][[0,2]]
    if np.linalg.norm(forward)<.01:
        return dict(latest=0,spatial=0),[]
    forward=forward/max(1e-8,np.linalg.norm(forward))
    right=right/max(1e-8,np.linalg.norm(right))
    def bearing(c):
        vec=np.asarray(c["world"])[[0,2]]-np.asarray(eye)[[0,2]]
        return math.degrees(math.atan2(float(vec@right),float(vec@forward)))
    def orientation(c):
        delta=bearing(c)
        if abs(delta)<=15:
            return 0
        return int(np.clip(math.copysign(math.floor(abs(delta)/30+.5),delta),-cap,cap))
    if not cues:
        return dict(latest=0,spatial=0),[]
    # Deduplicate real views by native action units before accumulating support on a common bearing.
    unique={}
    for cue in cues:
        x,y,z=cue["eye"]
        key=(round(x/.25),round(y/.25),round(z/.25),round(cue["heading"]/30)%12)
        if key not in unique or cue["score"]*cue["support"]>unique[key]["score"]*unique[key]["support"]:
            unique[key]=cue
    compressed=list(unique.values())
    angles=np.asarray([bearing(c) for c in compressed])
    weights=np.asarray([c["score"]*c["support"] for c in compressed])
    utilities={}
    for k in range(-cap,cap+1):
        delta=np.abs((angles-30*k+180)%360-180)
        # Ideal pinhole centering; outside horizontal field of view contributes zero.
        value=np.where(delta<79/2,np.cos(np.deg2rad(delta)*90/(79/2))**2,0.)
        utilities[k]=float(weights@value)
    best=min(utilities,key=lambda k:(-utilities[k],abs(k),k))
    return dict(latest=orientation(cues[-1]),spatial=best),[dict(t=c["t"],bearing=float(a),weight=float(w))
                                                       for c,a,w in zip(compressed,angles,weights)]


def one(case,row,seq,original,modules,gpu,choice_file):
    uid=case["uid"]
    if original["status"]!="observed":
        return dict(uid=uid,status="original_unbound")
    lib,detector,_=modules
    h,v=lib.h,lib.v
    sim,ep,_,_,tilt,table,mapping=lib.setup(row,gpu)
    try:
        agent=sim.get_agent(0)
        t=case["t"]
        visits={}
        image_keys=set()
        v.set_start(agent,ep)
        for i,s in enumerate(seq[:t+1]):
            if i>=max(0,t-12):
                obs=sim.get_sensor_observations()
                rgb=v.rgb_only(obs)
                key=v.sha(rgb.tobytes())
                cam=agent.get_state().sensor_states["rgb"]
                visit=(key,tuple(np.round(cam.position,4)),tuple(np.round(v.sem.q_wxyz(cam.rotation),5)))
                image_keys.add(key)
                if visit not in visits or i==t:
                    enc,boxes=detector.target_boxes(rgb,row["target_category"])
                    c=contour(obs,cam,boxes,enc,detector,v,i)
                    visits[visit]=c
                    if i==t:
                        last=original["source_detection"]["top"]
                        if (key!=original["yaw"][0]["rgb_sha"] or v.sha(obs["depth"].tobytes())!=original["yaw"][0]["depth_sha"]
                            or bool(boxes)!=(last is not None) or (boxes and (not np.allclose(boxes[0]["xyxy"],last["xyxy"],atol=1e-4)
                                                                            or abs(boxes[0]["confidence"]-last["confidence"])>1e-5))):
                            return dict(uid=uid,status="original_source_changed")
                        if c and c["mask_sha"]!=last["mask_sha"]:
                            return dict(uid=uid,status="source_contour_changed")
                        mat=v.sem.q_wxyz(cam.rotation)
                        eye=cam.position.copy()
                elif visits[visit]:
                    visits[visit]=dict(visits[visit],t=i)
            if i<t:
                h.actuate(agent,s["action"],tilt)
        cap=min(3,max(0,499-t))
        inputs=sorted((x for x in visits.values() if x is not None),key=lambda x:x["t"])
        decisions,bearings=choices(inputs,eye,mat,cap)
        source_yaw=original["online_yaw"]
        decisions["current"]=0 if not cap else {0:0,1:1,11:-1}[source_yaw]
        frozen=dict(uid=uid,t=t,remaining_budget=500-t,source_rgb=original["yaw"][0]["rgb_sha"],
                    cues=inputs,bearings=bearings,actions=decisions,unique_images=len(image_keys))
        if choice_file.exists():
            if json.loads(choice_file.read_text())!=frozen:
                raise ValueError("Past-only decision changed on retry")
        else:
            save(choice_file,frozen)
        targets=[g["semantic_id"] for g in mapping["goals"] if not g["reasons"]]
        def restore():
            v.set_start(agent,ep)
            for s in seq[:t]:
                h.actuate(agent,s["action"],tilt)
            if v.sha(v.rgb_only(sim.get_sensor_observations()).tobytes())!=frozen["source_rgb"]:
                raise ValueError("Fork source no longer matches")
        def result(cost,stop=False):
            raw=sim.get_sensor_observations()
            return dict(**snapshot(raw,targets,v),cost=cost,earlier_terminal=stop,
                        detection=detect(detector,raw,targets,row["target_category"],v))
        ends={"yaw0":result(0)}
        for k in sorted(set(decisions.values())-{0}):
            restore()
            for _ in range(abs(k)):
                h.actuate(agent,3 if k>0 else 2,tilt)
            ends["yaw"+str(k)]=result(abs(k))
        for cost in sorted({abs(v) for v in decisions.values()}):
            if not cost:
                ends["ordinary0"]=ends["yaw0"]
                continue
            restore()
            commands=seq[t:t+cost]
            done=0
            for s in commands:
                if s["action"]==0:
                    break
                h.actuate(agent,s["action"],tilt)
                done+=1
            ends["ordinary"+str(cost)]=result(done,done<cost)
        return dict(uid=uid,status="bound",complete=mapping["aligned"],endpoints=ends,actions=decisions,
                    choice_sha=digest(choice_file),stratum=case["stratum"],role=case["role"])
    finally:
        sim.close()


def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    guard=(a.out/"worker.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((a.source/"design.json").read_text())
    spec=dict(code=digest(Path(__file__)),source=digest(a.source/"design.json"),n=len(plan["rows"]),
        design="Post-hoc mechanism test on all registered 119 anchors. Up to 12 original actions of prior views plus current. Use measured in-range mask points to locate representative surface, one maximal support per camera pose bin. Compare latest measured cue, consensus projected visibility over directions, current-box centering, and each arm's ordinary equal-cost prefix. At most three native turns; reserve a STOP action within the 500 step cap. Choices sealed before rendering counterfactual outcomes. No fitted parameters, ground truth or source distances available to the choice function. Retain missing and stopped controls. Endpoints measured for target visibility, top mask IoU and actual legal class; no navigation efficacy claim.")
    p=a.out/"design.json"
    if not p.exists():save(p,spec)
    if json.loads(p.read_text())!=spec:raise ValueError("Changed protocol")
    choices_dir=a.out/"choices";choices_dir.mkdir(exist_ok=True)
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        meta={q["episode_uid"]:q for q in csv.DictReader(f)}
    uids={c["uid"] for c in plan["rows"]}
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seq={q["episode_uid"]:q["rows"] for q in map(json.loads,f) if q["episode_uid"] in uids}
    modules=common(a)
    statuses=Counter()
    for i,c in enumerate(plan["rows"]):
        uid=c["uid"];name=f"{i:03d}_{uid.replace(':','_')}.json";dest=a.out/name
        if not dest.exists():
            while True:
                if a.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                    time.sleep(5);continue
                with a.lock.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if a.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                    z=one(c,meta[uid],seq[uid],json.loads((a.source/name).read_text()),modules,a.gpu,choices_dir/name)
                break
            temp=dest.with_suffix(".new");save(temp,z);os.replace(temp,dest)
        status=json.loads(dest.read_text())["status"];statuses[status]+=1
        print(uid,status,flush=True)
    save(a.out/"complete.json",dict(n=len(uids),status=statuses,plan=digest(p)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","library","lock","out"):
        p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    args=p.parse_args()
    run(args)
