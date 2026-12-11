"""Bind intermediate native reviews, reached cameras and natural STOPs to physical goal instances."""
import argparse
import fcntl
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re
import time

import numpy as np
from near_view_forks import common
from source_pair import digest,save


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def tensor_sha(array):
    a=np.ascontiguousarray(array)
    h=hashlib.sha256(str((a.dtype.str,a.shape)).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def one(src, ep, inventory, target, modules, gpu):
    import yaml
    lib, service, _=modules
    v,h=lib.v,lib.h
    prefix=lines(src/"prefix.jsonl")
    calls=lines(src/"draws.jsonl")
    prelude=lines(src/"initial_fork.jsonl")
    rec=read(src/"record.json")
    actions_cfg=yaml.safe_load((src/"hydra/.hydra/config.yaml").read_text())["habitat"]["task"]["actions"]
    tilt={4:float(actions_cfg["look_up"]["tilt_angle"]),5:-float(actions_cfg["look_down"]["tilt_angle"])}
    if len(prefix)!=rec["action_count"] or len(calls)!=rec["review_calls"]:raise ValueError("Incomplete native record")
    observations={q["t"]:q for q in lines(next(src.glob("ch4_baseline*.jsonl"))) if q["event"]=="observations"}
    pattern=re.compile(r"^Step:\s*(\d+)\s*\|\s*Mode:\s*([^|]+?)\s*\|\s*Action:\s*(\d+)$")
    steps=[(int(m[1]),m[2],int(m[3])) for l in (src/"worker.log").read_text().splitlines() if (m:=pattern.fullmatch(l.strip()))]
    if [s[0] for s in steps]!=list(range(len(prefix))):raise ValueError("Native mode/action steps incomplete")
    modes=[dict(mode=k,first=(g:=list(group))[0][0],last=g[-1][0]) for k,group in itertools.groupby(steps,key=lambda s:s[1])]
    wanted={0,len(prefix)-1,*[q["t"] for q in calls],*[q["t"] for q in prelude],
            *[m["first"] for m in modes if m["mode"]=="navigate"]}
    sim=v.build_sim(inventory,gpu,policy_mesh=True)
    try:
        table=v.sem.semantic_table(Path(inventory["assets"]["semantic_labels"]["path"]))
        mapping=v.sem.goal_mapping(sim.semantic_scene,table,target,rec["category"])
        ids=[q["semantic_id"] for q in mapping["goals"] if not q["reasons"]]
        agent=sim.get_agent(0)
        v.set_start(agent,ep)
        paired={}
        for t,q in enumerate(prefix):
            if t in wanted:
                sensor=sim.get_sensor_observations()
                rgb=v.rgb_only(sensor)
                # Prefix logger hashes the native batched uint8 sensor tensor with dtype and shape.
                bound=tensor_sha(rgb[None,...])==q["pre"]["rgb"]
                guess=np.clip(sensor["depth"],.5,5.)
                dn=(guess-.5)/4.5
                depth_equal=tensor_sha(dn[None,...,None])==q["pre"]["depth"]
                abc=[c for c in observations[t]["candidates"] if c.get("original_review") in ("accept","reject")]
                d=dict(t=t,pre_sha=q["pre"],rgb_bound=bound,normalized_depth_bit_equal=depth_equal,
                       executed=q["action"],logged_native_action=steps[t][2],mode=steps[t][1],
                       recorded_reviews=[dict(box=c["box"],score=c["score"],verdict=c["original_review"]) for c in abc],
                       service_requests=[{k:z[k] for k in ("request","answer_sha256","seed")} for z in calls if z["t"]==t],
                       legal_semantic_ids=ids,source_sha=v.sha(rgb.tobytes()),detections=[])
                if bound:
                    enc,boxes=service.target_boxes(rgb,rec["category"])
                    gtmap=sensor["sem"]
                    for box in boxes:
                        m=service.mask(enc,box,rgb.shape[:2]).astype(bool)
                        box_norm=np.array(box["xyxy"])/[640,480,640,480]
                        matches=[c for c in abc if np.max(abs(box_norm-c["box"]))<.00005 and abs(box["confidence"]-c["score"])<1e-5]
                        truth=[]
                        for sid in ids:
                            surface=gtmap==sid
                            inter=int((surface&m).sum())
                            truth.append(dict(id=sid,iou=inter/max(1,int((surface|m).sum())),
                                              pixels=int(surface.sum()),mask_purity=inter/max(1,int(m.sum()))))
                        d["detections"].append(dict(**box,mask_pixels=int(m.sum()),truth=truth,
                            native_verdict=matches[0]["original_review"] if len(matches)==1 else None))
                paired[t]=d
            act=q["action"]
            h.actuate(agent,act,tilt)
        return dict(native=rec,goal_inventory_complete=mapping["aligned"],modes=modes,
                    prelude=prelude,paired=paired,prefix_sha=digest(src/"prefix.jsonl"),
                    reviews_sha=digest(src/"draws.jsonl"),events_sha=digest(next(src.glob("ch4_baseline*.jsonl"))))
    finally:sim.close()


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    g=(a.out/"lock").open("a");fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=read(a.study/"plan.json")
    protocol=read(a.source/"protocol.json")
    manifest=read(a.manifest)
    data,=[r for r in protocol["samples"] if r["uid"]==plan["uid"]]
    asset,=[r for r in manifest["inventory"] if r["scene"]==data["scene"]]
    data_path=Path(data["source"])
    if digest(data_path)!=data["source_sha256"]:raise ValueError("Source scene changed")
    with gzip.open(data_path,"rt") as f:dataset=json.load(f)
    ep=dataset["episodes"][data["row_index"]]
    if hashlib.sha256(json.dumps(ep,sort_keys=True).encode()).hexdigest()!=data["row_sha256"]:
        raise ValueError("Episode index mismatch")
    goals=[q for q in dataset["goals_by_category"][Path(ep["scene_id"]).name+"_"+data["category"]] if q.get("view_points")]
    design=dict(plan=digest(a.study/"plan.json"),source=digest(a.source/"protocol.json"),manifest=digest(a.manifest),code=digest(Path(__file__)),
        scope="Registered camera branches chosen post hoc. Bind every intermediate prelude and all actual review steps, first navigate and terminal camera to real action trace. Source per-instance pixel truth is offline only. Unbound observations kept explicitly.")
    spec=a.out/"protocol.json"
    if not spec.exists():save(spec,design)
    if read(spec)!=design:raise ValueError("Changed analysis")
    modules=common(a)
    for arm in plan["schedule"]:
        result=a.out/(arm+".json")
        if result.exists():continue
        while not (paths:=list((a.study/arm).glob("attempt_*/record.json"))):time.sleep(6)
        if len(paths)!=1:raise ValueError("More than one completed branch")
        while True:
            if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                time.sleep(5)
                continue
            with a.renderer_lock.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                output=one(paths[0].parent,ep,asset,goals,modules,a.gpu)
            break
        save(result,output)
        print(arm,sum(x["rgb_bound"] for x in output["paired"].values()),len(output["paired"]),flush=True)
    save(a.out/"complete.json",dict(n=len(plan["schedule"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("study","source","manifest","library","renderer_lock","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
