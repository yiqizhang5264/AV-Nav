"""Recover native spatial targets at weak cues along actual historical trajectories."""
import argparse
from collections import Counter
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from near_view_forks import common
from replay_handoff_landmarks import mask_outcome
from source_pair import ROOT,digest,save


def camera_points(det,sensor,legal,table):
    for trial in det["trials"]:
        for policy in ("native","without_near_gate"):
            z=trial[policy];g=z.get("goal")
            if g is None:continue
            x,y=map(round,g["camera_uv"]);ids=sensor["semantic"]
            patch=ids[max(0,y-1):y+2,max(0,x-1):x+2]
            sid=g["visible_id"]
            full=patch.size==9 and bool(np.all(patch==sid))
            g.update(neighborhood_consistent=full,raw_category=table.get(sid,{}).get("category"))
            if not (full and g["on_visible_depth"] and table.get(sid,{}).get("category")):
                g["surface"]="unknown"
            else:g["surface"]="legal" if sid in legal else "other_labelled"


def measure(master,row,seq,modules,a):
    lib,_,native=modules;h,v=lib.h,lib.v
    sim,ep,groups,cam,tilt,table,mapping=lib.setup(master,a.gpu)
    try:
        legal={q["semantic_id"] for q in mapping["goals"] if not q["reasons"]}
        if bool(mapping["aligned"])!=row["full_legal_inventory"]:raise ValueError("Changed semantic inventory")
        src=a.source/row["uid"].replace(":","_")
        agent=sim.get_agent(0)
        out={}
        for name,b in row["branches"].items():
            reported=json.loads((a.reviews/"calls"/(row["uid"].replace(":","_")+"_"+name+".json")).read_text())
            if reported["rgb_sha256"]!=b["rgb_sha256"]:raise ValueError("Review on another frame")
            elem=dict(achieved=b["achieved"],commands=b["commands"],review=reported.get("parsed"),
                      issued=reported.get("status")=="reviewed",request_sha=reported.get("request_sha256"))
            if not b["achieved"] or not b["detections"]:
                out[name]=dict(elem,status="unreached" if not b["achieved"] else "no_target_box")
                continue
            v.set_start(agent,ep);pitch=0
            for cmd in [q["action"] for q in seq[:row["source_t"]]]+b["commands"]:
                h.actuate(agent,cmd,tilt);pitch+=tilt.get(cmd,0)
            sensor=sim.get_sensor_observations()
            sha=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
            if sha(v.rgb_only(sensor))!=b["rgb_sha256"] or sha(sensor["depth"])!=b["depth_sha256"]:
                raise ValueError("Native historical camera is not reproduced")
            with np.load(src/(name+".npz"),allow_pickle=False) as f:
                mask=f["predicted_mask"].astype(np.uint8)
                if sha(f["depth"])!=b["depth_sha256"] or sha(mask)!=b["detections"][0]["mask_sha"]:
                    raise ValueError("Archived mask or metric depth changed")
            det=mask_outcome(sensor,mask,sorted(legal),table,native,row["category"],pitch==0)
            camera_points(det,sensor,legal,table)
            expected={s["instance"]:s["mask_iou"] for s in b["detections"][0]["gt"]}
            if any(abs(z["iou"]-expected[z["instance"]])>1e-12 for z in det["legal"]):
                raise ValueError("Reconstructed mask has different semantic overlap")
            positive=[i for i,k in expected.items() if k>=.5]
            role="matched" if len(positive)==1 else ("zero" if expected and max(expected.values())==0 and mapping["aligned"] else "unresolved")
            out[name]=dict(elem,status="observed",pitch=pitch,mask_role=role,
                      matched=positive[0] if len(positive)==1 else None,
                      confidence=b["detections"][0]["confidence"],rgb_sha=b["rgb_sha256"],mask_sha=sha(mask),**det)
        return out
    finally:sim.close()


def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    g=(a.out/"worker.lock").open("a");fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((a.source/"plan.json").read_text())
    scheme=dict(code=digest(Path(__file__)),source=digest(a.source/"plan.json"),reviews=digest(a.reviews/"summary.json"),
        target="All prior registered natural trajectories, actual source/stay, physical 0.25m forward, and unmodified original 1,3,6-step actions. Use complete original action/pitch prefix. Verify raw RGB and depth and the already sealed top mask. Simulated ID is offline only.",
        outcomes="Submit the existing top contour to an empty deployed native point cloud, with three seeds independent of actual Qwen verdict. A point must lie within 5cm of observed surface and on a homogeneous labelled 3x3 patch. Propagate incomplete inventory and tilted view separately. This conditioned fresh map differs from subsequent complete navigation.")
    spec=a.out/"design.json"
    if not spec.exists():save(spec,scheme)
    if json.loads(spec.read_text())!=scheme:raise ValueError("Changed cohort")
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        meta={q["episode_uid"]:q for q in csv.DictReader(f)}
    wanted=set(plan["ids"])
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        sequences={q["episode_uid"]:q["rows"] for q in map(json.loads,f) if q["episode_uid"] in wanted}
    modules=common(a)
    total=Counter()
    for i,uid in enumerate(plan["ids"]):
        name=f"{i:03d}_{uid.replace(':','_')}.json"
        src=a.source/name;dest=a.out/name;row=json.loads(src.read_text())
        if not dest.exists():
            out=dict(uid=uid,status=row["status"],original_success=row["original_success"],source_sha=digest(src),
                     source_t=row.get("source_t"),branches={})
            if row["acquired"]:
                while True:
                    if a.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                        time.sleep(4);continue
                    with a.lock.open("a") as f:
                        fcntl.flock(f,fcntl.LOCK_EX)
                        if a.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                        out["branches"]=measure(meta[uid],row,sequences[uid],modules,a)
                    break
            save(dest,out)
        data=json.loads(dest.read_text())
        if data["source_sha"]!=digest(src):raise ValueError("Changed source row")
        for arm,b in data["branches"].items():
            total[arm+"/"+b["status"]]+=1
            if b["status"]=="observed":
                tri=[s["native"].get("goal") for s in b["trials"]]
                tags=[(p or {}).get("surface","no_point") for p in tri]
                group=tags[0] if len(tags)==3 and len(set(tags))==1 else "unresolved"
                if b["pitch"]!=0:group="unresolved_pitch"
                total["/".join([arm,str(b["review"]),b["mask_role"],group])]+=1
    save(a.out/"summary.json",dict(registered=len(plan["ids"]),counts=total,design=digest(spec)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","reviews","library","lock","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
