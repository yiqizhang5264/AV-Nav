"""Execute target-facing retreat and equal-cost natural views at indexed native cloud admissions."""
import argparse
import csv
import fcntl
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from conditional_near_navigation import POLICY_SHA, eligible
from replay_handoff_landmarks import mask_outcome, native_boxes
from cloud_handoff import native_methods
from source_pair import HIST, ROOT, digest, save


def actions(forward, left, retreat_steps):
    # The body has no reverse command. Turn round, walk, then face the stored point.
    bearing = math.degrees(math.atan2(-left, forward + .25*retreat_steps))
    yaw = 180 if retreat_steps else 0
    n = round(((bearing - yaw + 180) % 360 - 180)/30)
    return ([3]*6 + [1]*retreat_steps if retreat_steps else []) + [3 if n > 0 else 2]*abs(n)


def selected(row):
    if row["arm"] == "empty":
        return eligible(row)
    if row["version"] != POLICY_SHA or not row["geometry_ok"]:
        return "unbound_version_or_geometry"
    frame = row["frames"].get(str(row["t"]))
    if not frame or frame["pitch"] or len(frame["proposals"]) != 1:
        return "unbound_or_nonunique_or_tilted"
    trials = frame["proposals"][0]["trials"]
    if len(trials) != 3 or not all(s["native"].get("goal") for s in trials):
        return "no_stable_return"
    return "test"


def common(a):
    head = subprocess.check_output(["git","-C",str(a.library),"rev-parse","HEAD"], text=True).strip()
    if not head.startswith("fc57d14"):
        raise ValueError("Historical renderer changed")
    sys.path.insert(0, str(a.library))
    import historical_longitudinal as lib
    h, v = lib.h, lib.v
    sys.path[:0] = [str(v.DEPLOY), str(ROOT/"checkout/beliefmapnav_failure_research/scripts"),
                    *filter(None,json.loads(HIST.read_text())["paths"])]
    import habitat_sim, magnum, requests
    import probe_semantic_windows as sem, probe_habitat_motion as motion, probe_action_geometry as geo
    from vlfm.vlm import server_wrapper as wire
    v.cv2,v.np,v.hs,v.sem,v.requests,v.wire = cv2,np,habitat_sim,sem,requests,wire
    h.np,h.mn,h.geo,h.motion = np,magnum,geo,motion
    if habitat_sim.__version__.split("+")[0] != "0.2.5":
        raise ValueError("Historical renderer mismatch")
    cv2.setNumThreads(1)
    return lib, v.Services(SimpleNamespace(yolo_port=17661,sam_port=17662)), native_methods()


def run_one(row, meta, seq, folder, modules, gpu):
    lib, detector, native = modules
    h, v = lib.h, lib.v
    t = row["t"]
    frame = row["frames"][str(t)]
    field = "without_near_gate" if row["arm"] == "empty" else "native"
    xyz = frame["proposals"][0]["trials"][0][field]["goal"]["camera_xyz"]
    head = actions(*xyz[:2], 0)
    arms = {"stay":[], "face":head}
    for n in (2,4):
        key = "retreat" + str(n)
        arms[key] = actions(*xyz[:2], n)
        arms["ordinary"+str(n)] = seq[t:t+len(arms[key])]
    engine,ep,groups,_,tilt,table,mapping = lib.setup(meta,gpu)
    ids = [g["semantic_id"] for g in mapping["goals"] if not g["reasons"]]
    if sorted(ids) != sorted(row["legal_ids"]):
        raise ValueError("Semantic inventory changed")
    folder.mkdir(exist_ok=True,parents=True)
    agent = engine.get_agent(0)
    outputs = {}
    try:
        for name, cmds in arms.items():
            v.set_start(agent, ep)
            for act in seq[:t]:
                h.actuate(agent,act,tilt)
            raw = engine.get_sensor_observations()
            if v.sha(v.rgb_only(raw).tobytes()) != frame["rgb_sha"] or v.sha(raw["depth"].tobytes()) != frame["depth_sha"]:
                raise ValueError("Physical fork differs from original registered source")
            st = agent.get_state()
            source = np.array(st.position)
            stopped, collisions, pitch, path_m, attempted = False,0,0,0.,[]
            enough_budget = t + len(cmds) < 500
            for act in cmds[:max(0,499-t)]:
                if act == 0:
                    stopped = True
                    break
                old = agent.get_state().position.copy()
                collisions += h.actuate(agent,act,tilt)
                path_m += float(np.linalg.norm(agent.get_state().position-old))
                pitch += tilt.get(act,0)
                attempted.append(act)
            st = agent.get_state()
            moved = float(np.linalg.norm(st.position-source))
            completed = enough_budget and not stopped and attempted == cmds
            if name.startswith("ordinary"):
                completed = completed and len(cmds)==len(arms[name.replace("ordinary","retreat")])
            elif name.startswith("retreat"):
                completed = completed and abs(moved -.25*cmds.count(1)) <= .04
            raw = engine.get_sensor_observations()
            rgb = v.rgb_only(raw)
            enc, boxes, model = native_boxes(detector,rgb,meta["target_category"])
            dets = []
            for box in sorted(boxes,key=lambda x:-x["confidence"]):
                mask = detector.mask(enc,box,raw["depth"].shape)
                data = mask_outcome(raw,mask,ids,table,native,meta["target_category"],pitch==0)
                if not dets:
                    if not cv2.imwrite(str(folder/(name+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
                        raise IOError("Could not save camera image")
                    np.savez_compressed(folder/(name+".npz"),predicted_mask=np.asarray(mask,dtype=np.uint8))
                dets.append(dict(**box,**data))
            outputs[name] = dict(commands=cmds,attempted=attempted,ordinary_stopped=stopped,
                enough_budget=enough_budget,achieved=completed,collisions=int(collisions),path_m=path_m,
                body_displacement_m=moved,xyz=st.position.tolist(),camera_q=v.sem.q_wxyz(st.sensor_states["rgb"].rotation),
                pitch=pitch,rgb_sha256=v.sha(rgb.tobytes()),depth_sha256=v.sha(raw["depth"].tobytes()),
                detector=model,detections=dets)
    finally:
        engine.close()
    base = outputs["stay"]["detections"]
    if len(base) != 1 or base[0]["xyxy"] != frame["proposals"][0]["xyxy"]:
        raise ValueError("Source gate changed")
    with np.load(folder/"stay.npz",allow_pickle=False) as saved:
        if v.sha(saved["predicted_mask"].tobytes()) != frame["proposals"][0]["mask_sha"]:
            raise ValueError("Source mask differs")
    return outputs


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    lock = (a.out/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan = json.loads((a.replay/"plan.json").read_text())
    design = dict(code_sha=digest(Path(__file__)),input_sha=digest(a.replay/"plan.json"),
        eligible="All registered uniquely reproduced canonical empty cases passing all three native near rejections with surviving bypass points; matching registered nonempty controls if three native points are returned. Level and bound camera. No use of terminal outcome, mask truth or counterfactual branch outcomes for selection.",
        primary="Physical 0.5 m retreat then yaw to the previous seed-0 perceptual point; unchanged original path for the same number of actions. Secondary: 1.0 m retreat with matched original path, and turn-only aim/stay. Original review acceptance is historical. For each reached endpoint separately measure a standardized native contour review of highest-scoring surviving native box.",
        endpoints="Same legal instance and returned point on its actual surface plus a positive native contour review; report zero-overlap, different legal instance, missed/ambiguous, original path ending earlier, blocked and costs. No terminal efficacy implied.")
    spec = a.out/"design.json"
    if not spec.exists():save(spec,design)
    if json.loads(spec.read_text()) != design:raise ValueError("Changed experiment registration")
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        meta={x["episode_uid"]:x for x in csv.DictReader(f)}
    keys={q["uid"] for q in plan["cases"]}
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        sequences={q["episode_uid"]:[x["action"] for x in q["rows"]] for q in map(json.loads,f)
                   if q["episode_uid"] in keys}
    modules=common(a)
    selected_pairs=set()
    for i,case in enumerate(plan["cases"]):
        uid=case["uid"]
        filename=f"{i:03d}_{uid.replace(':','_')}.json"
        src=a.replay/filename
        while not src.is_file():time.sleep(4)
        row=json.loads(src.read_text())
        status=selected(row)
        if row["arm"]=="empty" and status=="test":selected_pairs.add(row["pair"])
        if row["arm"]=="nonempty" and row["pair"] not in selected_pairs:status="paired_case_ineligible"
        path=a.out/filename
        if path.is_file():
            old=json.loads(path.read_text())
            if old["source_sha"] != digest(src) or old["selection"]!=status:raise ValueError("Fork registration changed")
            continue
        seq=sequences[uid]
        if modules[0].v.sha(bytes(seq))!=row["historical_action_sha"]:raise ValueError("Different action sequence")
        result=dict(uid=uid,category=meta[uid]["target_category"],scene=uid.rsplit(":",1)[0],
            row_index=int(uid.rsplit(":",1)[1]),row_sha256=row["episode_sha"],source_sha=digest(src),
            source_t=row["t"],pair=row["pair"],group=row["arm"],selection=status,
            original_success=row["source_outcome"],complete_legal_map=row["complete_legal_map"])
        if status=="test":
            while True:
                if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                    time.sleep(5)
                    continue
                with a.renderer_lock.open("a") as g:
                    fcntl.flock(g,fcntl.LOCK_EX)
                    if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                    result["branches"]=run_one(row,meta[uid],seq,a.out/uid.replace(":","_"),modules,a.gpu)
                break
        save(path,result)
        print(uid,status,flush=True)
    if not (a.out/"completed.json").exists():save(a.out/"completed.json",dict(n=len(plan["cases"]),design_sha=digest(spec)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("replay","library","out","renderer_lock"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
