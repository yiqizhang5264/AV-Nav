"""Bind target-relative calibration features to archival natural and near-contact cameras."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np


FIXED={
    "natural_transfer40_bound02/plan.json":"5c8ebbaae53ebbbaf71c23f3704e0bffa5d6c05baa88972f18daeaca4d3bdd10",
    "near_views01/design.json":"4f678157c48db950bedaf631254a24f57943f2619756dcc0ce369e9e8d8d595d",
    "oracle_stop_observation02/design.json":"51d4b82ac42e224fde24e4ddcb2bc638199c88abf0077720b724b2bcf049522f",
    "stop_pose_readout01/design.json":"667c4c580622f8c2be0f912a3afda11a3c82ba1126cc1ce2f0d54974d1a0cdc8",
    "landmark_replay01/plan.json":"f65a7fd665486f2d623d1e5650f0007029c9a3089a80c547a32a3e7837aaa66d"}


def sha(data):return hashlib.sha256(data).hexdigest()
def load(p):return json.loads(p.read_bytes())
def save(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,ensure_ascii=False,allow_nan=False)


def entries(live):
    for p,s in FIXED.items():
        if sha((live/p).read_bytes())!=s:raise ValueError("Modified registration "+p)
    rows=[]
    for group,folder in (("natural","natural_transfer40_bound02"),("near","near_views01")):
        for p in sorted((live/folder).glob("[0-9]*.json")):
            a=load(p)
            if group=="near" and a["selection"]!="test":continue
            rows.append(dict(group=group,cohort=group if group=="natural" else a["group"],uid=a["uid"],scene=a["scene"],file=str(p),sha=sha(p.read_bytes())))
    n=Counter(r["cohort"] for r in rows)
    if n!={"natural":40,"empty":47,"nonempty":43}:raise ValueError("Unexpected study enrollment "+str(n))
    return rows


def protocol(a):
    rows=entries(a.live)
    body=dict(sources=rows,signatures=FIXED,code=sha(Path(__file__).read_bytes()),
        features="Exact archived first box, its own SAM and raw depth behind renderer SHA checks. Native seed 0 camera-plane map replay only in horizontal views as in target-relative station protocol; joint score unknown in pitched views. Cache duplicate feature states by observation identity.",
        population="Published natural40, plus published 47 rejected and 43 matched nonempty cases; keep overlaps tagged. Primary source pose; all previously registered reached endpoint views secondary, include missing/no box/blocked. Original camera actions without new detection or review. Per-scene short rendering only, releasing shared resource.",
        expected="Use the six fixed original readouts and thresholds .80/.95. True native STOP at the same world position using original Habitat success cutoff with registered endpoint checks. No selection by STOP/instance, no fitting. Endpoints within an episode may repeat; publish both registered arm and source-only summaries.")
    a.out.mkdir(parents=True,exist_ok=True)
    p=a.out/"registration.json"
    if p.exists() and load(p)!=body:raise ValueError("Transfer registration changed")
    if not p.exists():save(p,body)
    return rows


def subset(rows,root):
    with (root/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        meta={r["episode_uid"]:r for r in csv.DictReader(f)}
    ids={r["uid"] for r in rows}
    seq={}
    with gzip.open(root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        for row in map(json.loads,f):
            if row["episode_uid"] in ids:seq[row["episode_uid"]]=[q["action"] for q in row["rows"]]
    if set(seq)!=ids:raise ValueError("Missing source actions")
    return meta,seq


def get_top(det,mask,depth,category,level,native,native_map,public_features,stored):
    if int(mask.sum())==0:raise ValueError("Reported box lacks mask")
    metric=depth[mask.astype(bool)];valid=metric[np.isfinite(metric)&(metric>.5)&(metric<5.)]
    if stored:
        if det["mask_pixels"]!=int(mask.sum()):raise ValueError("Independent original SAM area differs")
        trials=det["trials"]
    elif level:
        # Only the public map computation enters this row. No semantic map is passed.
        mapper,original,_,offset,fov,depth_filter=native
        d=depth_filter((depth.clip(.5,5.)-.5)/4.5,blur_type=None)
        trials=[]
        if not np.array_equal(d,np.ones_like(d)):
            fx=float(320/np.tan(np.deg2rad(79/2)))
            result=native_map.replay(mapper,original,native_map.ALIASES[category],d,mask,depth,fx,fov(fx,640),0,bool(offset(None,mask)))
            trials=[{"native":result}]
    else:trials=[]
    obs=dict(xyxy=det["xyxy"],confidence=det["confidence"],mask_pixels=int(mask.sum()),valid_pixels=len(valid),
             metric_quantiles=np.quantile(valid,[.1,.5,.9]).tolist() if len(valid) else None,trials=trials)
    return public_features(obs)


def render_scene(rows,meta,seq,engine,episode,tilt,lib,native,cloud,feature,output):
    h,v=lib.h,lib.v
    agent=engine.get_agent(0)
    for reg in rows:
        p=Path(reg["file"]);uid=reg["uid"];rr=load(p);natural=reg["group"]=="natural"
        rec=dict(**reg,status=rr.get("status","selected"),source_t=rr.get("source_t"),views={})
        output.append(rec)
        if not rr.get("branches"):continue
        setting=h.geo.settings(Path(meta[uid]["provenance_path"]).with_name("stderr.log"))
        ep=h.geo.episode_geometry(meta[uid],setting)[0]
        acts=seq[uid];t=rr["source_t"];rec["actions_sha"]=sha(bytes(acts))
        if natural and rec["actions_sha"]!=rr["original_actions_sha"]:raise ValueError("Original command sequence differs")
        folder=p.parent/uid.replace(":","_")
        for name,b in rr["branches"].items():
            o=dict(achieved=bool(b["achieved"]),commands=b["commands"] if natural else b["attempted"],x=None)
            rec["views"][name]=o
            if not b["achieved"]:
                o["binding"]="unreached";continue
            v.set_start(agent,ep)
            for act in acts[:t]:h.actuate(agent,act,tilt)
            initial=agent.get_state().position.copy()
            for act in o["commands"]:h.actuate(agent,act,tilt)
            st=agent.get_state()
            raw=engine.get_sensor_observations()
            rgb_sha=v.sha(v.rgb_only(raw).tobytes());depth=raw["depth"];depth_sha=v.sha(depth.tobytes())
            o.update(rgb=rgb_sha,depth=depth_sha,xyz=st.position.tolist(),camera_q=v.sem.q_wxyz(st.sensor_states["rgb"].rotation))
            dist_error=abs(np.linalg.norm(st.position-initial)-b.get("displacement_m",b.get("body_displacement_m")))
            xyz_error=None if natural else float(np.linalg.norm(st.position-b["xyz"]))
            o.update(distance_error=float(dist_error),archived_xyz_error=xyz_error)
            if rgb_sha!=b["rgb_sha256"] or depth_sha!=b["depth_sha256"] or dist_error>1e-4 or (xyz_error is not None and xyz_error>1e-5):
                o["binding"]="sensor_or_position_mismatch";continue
            o["binding"]="bound"
            pitch=sum(tilt.get(a,0) for a in acts[:t]+o["commands"])
            o.update(pitch=float(pitch),level=abs(pitch)<1e-5,proposed=len(b["detections"]))
            if not b["detections"]:continue
            det=b["detections"][0]
            with np.load(folder/(name+".npz")) as z:
                mask=np.ascontiguousarray(z["predicted_mask"],dtype=np.uint8)
                if natural and v.sha(z["depth"].tobytes())!=depth_sha:raise ValueError("Stored natural depth changed")
            if natural and v.sha(mask.tobytes())!=det["mask_sha"]:raise ValueError("Stored natural mask changed")
            o["mask_sha"]=v.sha(mask.tobytes())
            o["x"]=get_top(det,mask,depth,rr["category"],o["level"],native,cloud,feature,not natural)


def main(a):
    import fcntl
    rows=protocol(a)
    sys.path.insert(0,str(a.methods))
    from near_view_forks import common
    from source_pair import ROOT
    import cloud_handoff
    from score_stop_pose_calibration import public_features
    lib,_,native=common(SimpleNamespace(library=a.library))
    meta,seq=subset(rows,ROOT)
    by_scene=defaultdict(list)
    for r in rows:by_scene[r["scene"]].append(r)
    for scene,members in sorted(by_scene.items()):
        dst=a.out/(scene+".json")
        if dst.exists():continue
        while True:
            if a.lock.with_suffix(".priority").exists() or lib.v.free_gpu_mib(a.gpu)<6144:time.sleep(4);continue
            with a.lock.open("a") as hold:
                fcntl.flock(hold,fcntl.LOCK_EX)
                if a.lock.with_suffix(".priority").exists() or lib.v.free_gpu_mib(a.gpu)<6144:continue
                engine,ep,_,_,tilt,_,_=lib.setup(meta[members[0]["uid"]],a.gpu)
                records=[]
                try:render_scene(members,meta,seq,engine,ep,tilt,lib,native,cloud_handoff,public_features,records)
                finally:engine.close()
                save(dst,records)
                print(scene,len(records),Counter(o["binding"] for r in records for o in r["views"].values()),flush=True)
            break
    save(a.out/"complete.json",dict(scenes=len(by_scene),registered=len(rows),registration=sha((a.out/"registration.json").read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("live","out","methods","library","lock"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    main(p.parse_args())
