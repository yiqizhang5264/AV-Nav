"""Observe native cloud writes at historical accepted-but-empty landmarks and matched nonempty controls."""
import argparse
import csv
import fcntl
import json
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from cloud_handoff import ALIASES, native_methods, replay
from source_pair import HIST, ROOT, digest, save


def register(rows):
    failures=sorted((r for r in rows if r["first_empty"]),key=lambda r:r["uid"])
    pool={r["uid"]:r for r in rows if r["first"] and r["first"]["post"]=="map_post_true" and not r["first_empty"]}
    selected=[]
    for r in failures:
        a=r["first_empty"]
        def cost(z):
            x=z["first"]
            return (r["version"]!=z["version"],r["scene"]!=z["scene"],r["category"]!=z["category"],
                    abs(float(r["initial_geodesic_m"])-float(z["initial_geodesic_m"])),
                    abs(a["t"]-x["t"]),z["uid"])
        c=min(pool.values(),key=cost)
        pool.pop(c["uid"])
        for z,f,g in ((r,"first_empty","empty"),(c,"first","nonempty")):
            ev=z[f]
            selected.append(dict(uid=z["uid"],pair=r["uid"],arm=g,t=ev["t"],event=ev,
                                 version=z["version"],source_outcome=z["success"],match_key=list(cost(c))))
    return selected


def mask_outcome(raw,mask,ids,table,native,cat,horizontal):
    mapper,original,bypass,offset,fov,depth_filter=native
    depth=raw["depth"]
    d=depth_filter((depth.clip(.5,5.)-.5)/4.5,blur_type=None)
    mask=np.asarray(mask,dtype="uint8")
    labels=raw["semantic"]
    counts=Counter(int(x) for x in labels[mask.astype(bool)])
    gt=[]
    for i in ids:
        inter=counts[i]
        denominator=int(np.count_nonzero(labels==i))+int(mask.sum())-inter
        gt.append(dict(instance=i,iou=inter/max(1,denominator),intersection=inter,purity=inter/max(1,int(mask.sum()))))
    info=dict(mask_pixels=int(mask.sum()),legal=gt,dominant=[dict(id=i,raw=table.get(i,{}).get("category"),count=n)
              for i,n in counts.most_common(3)],trials=[],horizontal=horizontal)
    if np.array_equal(d,np.ones_like(d)):
        info["unknown"]="would_use_monocular_depth"
        return info
    fx=float(320/np.tan(np.deg2rad(79/2)))
    outer=bool(offset(None,mask))
    for seed in (0,1,2):
        args=(ALIASES[cat],d,mask,depth,fx,fov(fx,640),seed,outer)
        a=replay(mapper,original,*args)
        c=replay(mapper,bypass,*args) if a["reason"]=="non_toilet_near" else a.copy()
        for item in (a,c):
            # Admission distance is invariant to camera rotation. Only the level-camera
            # native planar goal and clear cone are reproduced by the identity transform.
            if not horizontal:
                item.pop("goal",None)
                item["after_clear"]=None
            elif item.get("goal"):
                pt=item["goal"]
                u,v=map(round,pt["camera_uv"])
                sid=int(labels[v,u])
                raw_z=pt["raw_depth_m"]
                pt.update(visible_id=sid,visible_legal=sid in ids,
                          on_visible_depth=raw_z is not None and abs(pt["camera_z_m"]-raw_z)<=.05)
        info["trials"].append(dict(seed=seed,native=a,without_near_gate=c))
    return info


def native_boxes(service,rgb,cat):
    enc,boxes=service.target_boxes(rgb,cat)
    kept=[b for b in boxes if b["confidence"]>=.8]
    if kept:return enc,kept,"yolov7"
    # This is the original fallback's single category prompt, including service-side parsing.
    response=service.http.post("http://127.0.0.1:14181/gdino",
                               json=dict(image=enc,caption=ALIASES[cat]),timeout=(4,90))
    response.raise_for_status()
    raw=response.json()
    if len({len(raw[k]) for k in ("boxes","logits","phrases")})!=1:raise ValueError("Malformed DINO return")
    h,w=rgb.shape[:2]
    for phrase,xyxy,score in zip(raw["phrases"],raw["boxes"],raw["logits"]):
        if phrase==ALIASES[cat] and score>=.4:
            kept.append(dict(xyxy=(np.array(xyxy)*[w,h,w,h]).tolist(),confidence=float(score)))
    return enc,kept,"gdino"


def trial(case,row,seq,lib,h,v,service,native,gpu):
    center=case["t"]
    future=case["event"]["map_true"]
    wanted={max(0,min(len(seq)-1,center+k)) for k in (-2,-1,0,1,3,6)}
    wanted.add(0)
    if future:wanted.add(future["t"])
    engine,ep,groups,camera,tilt,table,mapping=lib.setup(row,gpu)
    try:
        agent=engine.get_agent(0)
        v.set_start(agent,ep)
        ids=[g["semantic_id"] for g in mapping["goals"] if not g["reasons"]]
        dist=h.geo.distance_query(v.hs,engine.pathfinder,np.concatenate([g[2] for g in groups]))
        frames={}
        pitch=0
        last_distance=None
        for t,(_,act) in enumerate(seq):
            st=agent.get_state()
            if t in wanted:
                data=engine.get_sensor_observations()
                cam=st.sensor_states["rgb"]
                frames[t]=dict(rgb=v.rgb_only(data).copy(),depth=data["depth"].copy(),semantic=data["semantic"].copy(),
                    camera_position=cam.position.tolist(),camera_rotation=v.sem.q_wxyz(cam.rotation),
                    pitch=pitch,distance=dist(st.position))
            if t==len(seq)-1:last_distance=dist(st.position)
            h.actuate(agent,act,tilt)
            pitch+=tilt.get(act,0)
        terminal=dist(agent.get_state().position)
        metrics=json.loads(row["metrics_json"])
        truth_terminal=float(metrics["distance_to_goal"])
        samples=[(terminal,truth_terminal),(last_distance,truth_terminal+float(metrics["distance_to_goal_reward"])),
                 (frames[center]["distance"],case["event"]["current_distance_m"])]
        geom=all(x is not None and y is not None and abs(x-y)<=.01 for x,y in samples)
        binding=h.image_binding(camera,{t:Path(row["image_dir"])/f"{t}.jpg" for t in wanted},frames)
        result=dict(**case,episode_sha=row["dataset_row_sha256"],historical_action_sha=v.sha(bytes(act for _,act in seq)),
                    legal_ids=ids,complete_legal_map=mapping["aligned"],distance_checks=samples,geometry_ok=geom,
                    image_binding=binding,frames={})
        if not geom:return result
        # Only the indexed time was selected by an original accepted write. Later reconstructed
        # observations are measured even when the original system was not confirming a target.
        for t in sorted(wanted):
            if t<center or binding[t]["binding"]=="unbound":continue
            fr=frames[t]
            enc,boxes,model=native_boxes(service,fr["rgb"],row["target_category"])
            record=dict(pitch=fr["pitch"],mode=seq[t][0],action=seq[t][1],camera=fr["camera_position"],
                        rotation=fr["camera_rotation"],rgb_sha=v.sha(fr["rgb"].tobytes()),
                        depth_sha=v.sha(fr["depth"].tobytes()),detector=model,proposals=[])
            for box in boxes:
                m=service.mask(enc,box,fr["depth"].shape)
                info=mask_outcome(fr,m,ids,table,native,row["target_category"],fr["pitch"]==0)
                record["proposals"].append(dict(box,mask_sha=v.sha(m.astype("uint8").tobytes()),**info))
            result["frames"][t]=record
        return result
    finally:engine.close()


def main(a):
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        master={r["episode_uid"]:r for r in csv.DictReader(f)}
    rows=list(map(json.loads,a.landmarks.open()))
    if len(master)!=len(rows) or {r["uid"] for r in rows}!=set(master):raise ValueError("Incomplete source cohorts")
    cases=register(rows)
    code=subprocess.check_output(["git","-C",str(a.library),"rev-parse","HEAD"],text=True).strip()
    if not code.startswith("fc57d14"):raise ValueError("Wrong physical replay helper")
    spec=dict(source_sha=digest(a.landmarks),code=digest(Path(__file__)),physical_helper=code,
        rule="First returned empty after an accepted mask per original episode; unique same-version/scene/category controls in lexicographic match order followed by initial distance and time. Endpoint unobserved if registration fails; multibox ID ambiguous.",
        comparison="Single reproduced native selected-class proposal only for attribution. Complete native cloud before clearance against original post-write print. All alternate outputs and unbound cases retained. No policy intervention.",cases=cases)
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=a.out/"plan.json"
    if protocol.exists():
        if json.loads(protocol.read_text())!=spec:raise ValueError("Registered landmarks changed")
    else:save(protocol,spec)
    native=native_methods()
    sys.path.insert(0,str(a.library))
    import historical_longitudinal as lib
    h,v=lib.h,lib.v
    sys.path[:0]=[str(v.DEPLOY),str(ROOT/"checkout/beliefmapnav_failure_research/scripts"),
                  *filter(None,json.loads(HIST.read_text())["paths"])]
    import habitat_sim, magnum, requests
    import probe_semantic_windows as sem, probe_habitat_motion as motion, probe_action_geometry as geo
    from vlfm.vlm import server_wrapper as wire
    v.cv2,v.np,v.hs,v.sem,v.requests,v.wire=cv2,np,habitat_sim,sem,requests,wire
    h.np,h.mn,h.geo,h.motion=np,magnum,geo,motion
    if v.hs.__version__.split("+")[0]!="0.2.5":raise ValueError("Historical renderer differs")
    cv2.setNumThreads(1)
    service=v.Services(SimpleNamespace(yolo_port=17661,sam_port=17662))
    for n,case in enumerate(cases):
        path=a.out/f"{n:03d}_{case['uid'].replace(':','_')}.json"
        if path.exists():continue
        row=master[case["uid"]]
        seq=h.mode_actions(row)
        while True:
            if a.renderer_lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:
                time.sleep(5)
                continue
            with a.renderer_lock.open("a") as g:
                fcntl.flock(g,fcntl.LOCK_EX)
                if a.renderer_lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:continue
                record=trial(case,row,seq,lib,h,v,service,native,a.gpu)
            break
        save(path,record)
        print(n,case["uid"],record["geometry_ok"],len(record["frames"]),flush=True)
    if not (a.out/"complete.json").exists():
        save(a.out/"complete.json",dict(sources=len(cases),protocol_sha=digest(protocol)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("landmarks","library","out","renderer_lock"):p.add_argument(key,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    main(p.parse_args())
