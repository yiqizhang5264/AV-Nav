"""Test the frozen short-query decision on weak cues along unmodified historical exploration."""
import argparse
from collections import defaultdict
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from near_view_forks import common
from lock_query_motion import MODEL
from query_motion_policy import choose, features
from source_pair import ROOT, digest, save


def sha(data):
    return hashlib.sha256(data).hexdigest()


def enroll(master,previous):
    previous_ids={json.loads(p.read_text())["uid"] for p in previous.glob("*/trajectory.json")}
    if len(previous_ids)!=20:raise ValueError("Historical comparison sample changed")
    by_scene=defaultdict(list)
    for uid,row in master.items():
        if uid not in previous_ids:by_scene[row["scene_id"]].append(uid)
    if len(by_scene)!=20 or len(master)!=2000:raise ValueError("Unexpected historical cohort")
    salt="ch4-natural-transfer-first-weak-v1-20261212"
    keys=[]
    for scene,pool in sorted(by_scene.items()):
        ranked=sorted(pool,key=lambda uid:sha((salt+"/"+uid).encode()))
        keys.extend(ranked[:2])
    return keys


def snapshot(v,service,row,sensor,legal_ids,table,name,folder,commands,completed):
    rgb=v.rgb_only(sensor)
    enc,boxes=service.target_boxes(rgb,row["target_category"])
    dets=[]
    for i,b in enumerate(boxes[:1]):
        mask=service.mask(enc,b,rgb.shape[:2]).astype(np.uint8)
        sid=sensor["semantic"]
        gt=[]
        for j in legal_ids:
            inter=int(np.count_nonzero((sid==j)&(mask!=0)))
            union=int((sid==j).sum())+int(mask.sum())-inter
            gt.append(dict(instance=j,intersection=inter,mask_iou=inter/max(1,union)))
        values,counts=np.unique(sid[mask!=0],return_counts=True)
        dom=int(values[np.argmax(counts)]) if len(values) else None
        dets.append(dict(**b,gt=gt,dominant_id=dom,dominant_label=table.get(dom,{}).get("category"),
                         mask_sha=sha(mask.tobytes())))
        if not cv2.imwrite(str(folder/(name+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):raise IOError(name)
        np.savez_compressed(folder/(name+".npz"),predicted_mask=mask,depth=sensor["depth"])
    return dict(rgb_sha256=sha(rgb.tobytes()),depth_sha256=sha(sensor["depth"].tobytes()),
                commands=commands,achieved=completed,detections=dets)


def replay(row,seq,models,a,modules,folder,*,sequential_metrics=False):
    lib,service,_=modules
    h,v=lib.h,lib.v
    engine,ep,groups,cam,tilt,table,mapping=lib.setup(row,a.gpu)
    uid=row["episode_uid"]
    result=dict(uid=uid,scene=uid.rsplit(":",1)[0],row_index=int(uid.rsplit(":",1)[1]),
                category=row["target_category"],row_sha256=row["dataset_row_sha256"],
                captured=False,acquired=False,full_legal_inventory=mapping["aligned"],
                original_actions_sha=sha(bytes(s["action"] for s in seq)),explore=0,unique_rgb_queries=0)
    folder.mkdir(exist_ok=True,parents=True)
    pred=folder/"frozen.json"
    try:
        agent=engine.get_agent(0)
        v.set_start(agent,ep)
        ids=[g["semantic_id"] for g in mapping["goals"] if not g["reasons"]]
        gps=h.geo.distance_query(v.hs,engine.pathfinder,np.concatenate([g[2] for g in groups]))
        pitch=0
        t0=None
        cache={}
        last=None
        native_order={}
        for t,s in enumerate(seq):
            act=s["action"]
            st=agent.get_state()
            if sequential_metrics:
                native_order[t]=gps(st.position)
            if t==len(seq)-1:last=gps(st.position)
            if s["mode"]=="explore" and act in (1,2,3) and pitch==0:
                result["explore"]+=1
                if t0 is None and t<499:
                    sensor=engine.get_sensor_observations()
                    rgb=v.rgb_only(sensor)
                    key=sha(rgb.tobytes())
                    if key not in cache:
                        enc,boxes=service.target_boxes(rgb,row["target_category"])
                        cache[key]=boxes
                        result["unique_rgb_queries"]+=1
                    boxes=cache[key]
                    if boxes and boxes[0]["confidence"]<.8:
                        enc=v.wire.image_to_str(rgb,quality=90)
                        mask=service.mask(enc,boxes[0],rgb.shape[:2]).astype(np.uint8)
                        if mask.any():
                            t0=t
                            norm=np.clip((sensor["depth"]-.5)/4.5,0.,1.)
                            x=features(boxes[0]["confidence"],mask,norm)
                            frozen=dict(uid=uid,step=t,features=x,source_rgb=key,
                                        source_mask_sha=sha(mask.tobytes()),model_sha=MODEL,
                                        arms={m:choose(params,m,x) for m,params in models.items()})
                            if pred.exists():
                                if json.loads(pred.read_text())!=frozen:raise ValueError("Natural source decision changed")
                            else:save(pred,frozen)
                            result.update(captured=True,source_t=t,choices=frozen["arms"],frozen_sha=digest(pred))
            h.actuate(agent,act,tilt)
            pitch+=tilt.get(act,0)
        metrics=json.loads(row["metrics_json"])
        final=gps(agent.get_state().position)
        expected=float(metrics["distance_to_goal"])
        result.update(original_success=int(metrics["success"]),original_spl=metrics["spl"],
                      terminal=[final,expected],preterminal=[last,expected+float(metrics["distance_to_goal_reward"])])
        if any(a is None or abs(a-b)>.01 for a,b in (result["terminal"],result["preterminal"])):
            return dict(result,status="unbound_trajectory")
        if t0 is None:return dict(result,status="no_eligible_cue")
        wanted={0,t0,max(0,t0-1),*set(min(len(seq)-1,t0+n) for n in (1,3,6))}
        v.set_start(agent,ep)
        frames={}
        for t,s in enumerate(seq[:max(wanted)+1]):
            if t in wanted:
                d=engine.get_sensor_observations()
                sr=agent.get_state().sensor_states["rgb"]
                frames[t]=dict(rgb=v.rgb_only(d).copy(),camera_position=sr.position.tolist(),camera_rotation=v.sem.q_wxyz(sr.rotation))
                if t==t0:
                    d0=native_order[t] if sequential_metrics else gps(agent.get_state().position)
                    if d0 is None or seq[t]["distance_m"] is None or abs(d0-seq[t]["distance_m"])>.01:
                        return dict(result,status="unbound_source_geodesic")
            h.actuate(agent,s["action"],tilt)
        bound=h.image_binding(cam,{t:Path(row["image_dir"])/f"{t}.jpg" for t in wanted},frames)
        result["binding"]=bound[t0]
        if bound[t0]["binding"]=="unbound":return dict(result,status="unbound_source_image")
        frozen=json.loads(pred.read_text())
        cmds={"stay":[],"forward":[1]}
        for n in (1,3,6):cmds["original"+str(n)]=[q["action"] for q in seq[t0:t0+n]]
        branches={}
        for name,acts in cmds.items():
            v.set_start(agent,ep)
            for s in seq[:t0]:h.actuate(agent,s["action"],tilt)
            if sha(v.rgb_only(engine.get_sensor_observations()).tobytes())!=frozen["source_rgb"]:
                raise ValueError("Fork source was not restored")
            origin=agent.get_state().position.copy()
            attempted=[]
            for cmd in acts:
                if cmd==0:break
                h.actuate(agent,cmd,tilt)
                attempted.append(cmd)
            endpoint=engine.get_sensor_observations()
            moved=float(np.linalg.norm(agent.get_state().position-origin))
            achieved=(attempted==acts and (name!="forward" or abs(moved-.25)<=.04))
            if name.startswith("original"):achieved=achieved and len(acts)==int(name[len("original"):])
            d=snapshot(v,service,row,endpoint,ids,table,name,folder,attempted,achieved)
            d["displacement_m"]=moved
            branches[name]=d
        data=branches["stay"]
        if (data["rgb_sha256"]!=frozen["source_rgb"] or len(data["detections"])!=1
                or data["detections"][0]["mask_sha"]!=frozen["source_mask_sha"]):
            raise ValueError("Scheduled source differs from measured fork")
        return dict(result,status="bound",acquired=True,branches=branches)
    finally:engine.close()


def run(a):
    if digest(a.model)!=MODEL:raise ValueError("Expected frozen trained query policy")
    a.out.mkdir(parents=True,exist_ok=True)
    guard=(a.out/"worker.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    master_path=ROOT/"data/episode_master_index.csv"
    with master_path.open(encoding="utf-8-sig",newline="") as f:
        master={q["episode_uid"]:q for q in csv.DictReader(f)}
    ids=enroll(master,a.previous)
    design=dict(ids=ids,master=digest(master_path),model=MODEL,code=digest(Path(__file__)),
       source="Two hash-ordered episodes per each of 20 historical scenes, exclude only previous one-per-scene longitudinal sample. Selection blind to category, outcome, distance and known landmarks. Historical discovery scenes, not final generalization.",
       rule="First real level-camera native explore forward/yaw step with strongest YOLO target proposal below .80 and nonempty deployed clean SAM mask. Identical RGB cached within episode. Source decision committed before endpoint inference. Six-action later original-route observation may be right-censored.",
       analysis="All 40 in denominator, report failures to register and no cue separately, assess original natural move/call/late target evidence vs conditional one-step camera at this actual time.")
    spec=a.out/"plan.json"
    if not spec.exists():save(spec,design)
    if json.loads(spec.read_text())!=design:raise ValueError("Cohort changed")
    models=json.loads(a.model.read_text())["models"]
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seq={q["episode_uid"]:q["rows"] for q in map(json.loads,f) if q["episode_uid"] in ids}
    modules=common(a)
    for i,uid in enumerate(ids):
        path=a.out/f"{i:03d}_{uid.replace(':','_')}.json"
        if path.exists():continue
        while True:
            if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                time.sleep(5)
                continue
            with a.renderer_lock.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                record=replay(master[uid],seq[uid],models,a,modules,a.out/uid.replace(":","_"))
            break
        save(path,record)
        print(uid,record["status"],flush=True)
    save(a.out/"complete.json",dict(n=len(ids),plan_sha=digest(spec)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("model","previous","library","renderer_lock","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
