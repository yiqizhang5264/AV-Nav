"""Measure target visibility at matched real poses on routes that never reached a legal STOP."""
import argparse
from collections import Counter
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from near_view_forks import common
from source_pair import ROOT, digest, save


def priority(uid):
    return hashlib.sha256(("ch4-route-visibility/20261212/" + uid).encode()).hexdigest()


def bucket(distance):
    return int(np.searchsorted([.5, 1., 3.], distance, side="right"))


def enroll(census, traces, master):
    pools = {i: [] for i in range(4)}
    successes = {}
    for uid, q in traces.items():
        d = np.asarray(q["cached_distance_trace_m"][:-1])
        if len(d) != q["action_count"] or not np.isfinite(d).all():
            raise ValueError("Invalid archived before-action distances")
        checked = json.loads((census / "episodes" / (uid.replace(":", "_") + ".json")).read_text())
        if not checked["bound"] or ((d < .1).any() != bool(checked["legal_steps"])):
            raise ValueError("Incompatible native STOP census")
        if q["success"]:
            successes[uid] = d
        elif not checked["legal_steps"]:
            t = int(np.argmin(d))
            pools[bucket(d[t])].append((uid, t, float(d[t])))
    if len(traces) != 2000 or sum(map(len, pools.values())) != 583:
        raise ValueError("Wrong route cohort")
    # Select without any access to target visibility, detections, type of failure or video.
    chosen = [item for i in pools for item in sorted(pools[i], key=lambda a: priority(a[0]))[:16]]
    used = set()
    pairs = []
    for uid, t, dist in chosen:
        failure = master[uid]
        candidates = []
        for key, values in successes.items():
            control = master[key]
            if key in used or any(failure[k] != control[k] for k in ("scene_id", "target_category", "policy_sha256")):
                continue
            end = int(np.flatnonzero(values < .1)[0])
            if not end:
                continue
            ix = int(np.argmin(np.abs(values[:end] - dist)))
            error = abs(float(values[ix]) - dist)
            if error <= .25 and bucket(float(values[ix])) == bucket(dist):
                candidates.append((error, priority(key), key, ix, float(values[ix])))
        pair = dict(uid=uid, role="failure", t=t, d=dist, stratum=bucket(dist), partner=None)
        pairs.append(pair)
        if candidates:
            _, _, key, ix, value = min(candidates)
            used.add(key)
            pair["partner"] = key
            pairs.append(dict(uid=key, role="matched_success", t=ix, d=value, stratum=bucket(dist), partner=uid))
    return dict(rows=pairs, population={k: len(v) for k, v in pools.items()},
        design="16 salted-hash sampled failures in each of four closest-distance strata [0.1,0.5), [0.5,1), [1,3), [3,inf). Use first actual pre-action position at minimum official distance. Greedy success matched without replacement on scene/category/policy, same distance stratum and within 0.25m, mode unconstrained, before first official legal location. Keep unmatched. Diagnostics only: privilege used only in enrollment and scoring, never by camera controller. No final scenes.",
        views="Twelve distinct 30-degree headings reached by native turns at fixed natural pitch and body position; compare target-specific visible pixels, relative to original and up to 11 equal-cost original actions (natural earlier STOP retained). Online arm: one yaw step toward the highest current YOLO proposal when the box midpoint lies more than half a yaw step from the optical axis, otherwise no move. Baselines: stay, opposite yaw and cost-matched ordinary action. Source and selected controls score the actual top YOLO/SAM mask and measured depth, no VLM. Full yaw sweep is an offline upper bound only for visibility at that body location and pitch.",
        scope="Report each distance stratum separately, paired initial pitch/mode/remaining budget and unbound cameras. Incomplete legal inventory can show positive target visibility but cannot certify a negative. Reaching a view does not establish legal stopping or recovery.")


def snapshot(raw, ids, v):
    rgb = v.rgb_only(raw)
    return dict(rgb_sha=v.sha(rgb.tobytes()), depth_sha=v.sha(raw["depth"].tobytes()),
                gt={str(j): int(np.count_nonzero(raw["semantic"] == j)) for j in ids})


def detect(service, raw, ids, goal, v):
    rgb = v.rgb_only(raw)
    enc, boxes = service.target_boxes(rgb, goal)
    if not boxes:
        return dict(count=0, top=None)
    box = boxes[0]
    mask = service.mask(enc, box, rgb.shape[:2]).astype(bool)
    gt = raw["semantic"][mask]
    counts = []
    for i in ids:
        inter = int(np.count_nonzero(gt == i))
        denom = int(mask.sum()) + int(np.count_nonzero(raw["semantic"] == i)) - inter
        counts.append(dict(instance=i, overlap=inter, iou=inter / max(1, denom)))
    dep = raw["depth"][mask]
    valid = dep[(dep > .5) & (dep < 5.) & np.isfinite(dep)]
    return dict(count=len(boxes), top=dict(**box, mask_pixels=int(mask.sum()), legal=counts,
                metric_fraction=len(valid) / max(1, len(dep)),
                median_metric=float(np.median(valid)) if len(valid) else None, mask_sha=v.sha(mask.tobytes())))


def acquire(case, meta, seq, modules, gpu):
    lib, detector, _ = modules
    h, v = lib.h, lib.v
    eng, ep, groups, binding_cam, tilt, _, mapping = lib.setup(meta, gpu)
    try:
        t = case["t"]
        agent = eng.get_agent(0)
        v.set_start(agent, ep)
        ids = [g["semantic_id"] for g in mapping["goals"] if not g["reasons"]]
        needed = {0, max(0,t-1), t, min(t+1,len(seq)-1)}
        geo = h.geo.distance_query(v.hs, eng.pathfinder, np.concatenate([g[2] for g in groups]))
        frames = {}
        pitch = 0
        for i, step in enumerate(seq[:max(needed)+1]):
            d = geo(agent.get_state().position)
            if i in needed:
                data = eng.get_sensor_observations()
                camera = agent.get_state().sensor_states["rgb"]
                frames[i] = dict(rgb=v.rgb_only(data).copy(), camera_position=camera.position.tolist(),
                                 camera_rotation=v.sem.q_wxyz(camera.rotation))
            if i == t:
                source_d, source_pitch = d, pitch
            h.actuate(agent, step["action"], tilt)
            pitch += tilt.get(step["action"], 0)
        bound = h.image_binding(binding_cam, {i:Path(meta["image_dir"]) / f"{i}.jpg" for i in needed}, frames)[t]
        result = dict(**case, complete_inventory=mapping["aligned"], source_pitch=source_pitch,
                      source_mode=seq[t]["mode"], remaining=len(seq)-t, source_d=source_d,
                      binding=bound, category=meta["target_category"], legal_ids=ids)
        if bound["binding"] == "unbound" or source_d is None or abs(source_d-case["d"]) > .01:
            return dict(result, status="unbound")
        def restore():
            v.set_start(agent, ep)
            for s in seq[:t]:
                h.actuate(agent, s["action"], tilt)
            return eng.get_sensor_observations()
        source = restore()
        rgb = v.rgb_only(source)
        if not np.array_equal(rgb,frames[t]["rgb"]):
            raise ValueError("Physical source did not reproduce")
        sdet = detect(detector, source, ids, result["category"], v)
        choice = 0
        if sdet["top"]:
            x0, _, x1, _ = sdet["top"]["xyxy"]
            angle = np.rad2deg(np.arctan(((x0+x1)/2-320)/(320/np.tan(np.deg2rad(79/2)))))
            choice = (1 if angle > 0 else 11) if abs(angle) > 15 else 0
        result.update(online_yaw=choice, source_detection=sdet, yaw=[], ordinary=[], detectors={})
        position = agent.get_state().position.copy()
        prev = source
        for index in range(12):
            if index:
                h.actuate(agent,3,tilt)
                prev = eng.get_sensor_observations()
            if np.linalg.norm(agent.get_state().position-position) > 1e-4:
                raise ValueError("Yaw changed agent translation")
            result["yaw"].append(snapshot(prev,ids,v))
            if index in {0,choice,(-choice)%12}:
                result["detectors"]["yaw"+str(index)] = sdet if not index else detect(detector,prev,ids,result["category"],v)
        h.actuate(agent,3,tilt)
        # Restoring the original prefix exactly avoids accumulation of quaternion rounding.
        restore()
        for step in seq[t:t+11]:
            action = step["action"]
            if action == 0:
                break
            h.actuate(agent,action,tilt)
            prev = eng.get_sensor_observations()
            result["ordinary"].append(dict(action=action, **snapshot(prev,ids,v)))
            if len(result["ordinary"]) == 1 and choice:
                result["detectors"]["ordinary1"] = detect(detector,prev,ids,result["category"],v)
        return dict(result,status="observed")
    finally:
        eng.close()


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    guard=(a.out / "worker.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old=ROOT / "diagnostics/full_opportunities_01/episodes.jsonl"
    with (ROOT / "data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        master={q["episode_uid"]:q for q in csv.DictReader(f)}
    with old.open() as f:
        traces={q["episode_uid"]:q for q in map(json.loads,f)}
    spec=enroll(a.census,traces,master)
    spec.update(code=digest(Path(__file__)),source=digest(old),census=digest(a.census/"summary.json"))
    path=a.out/"design.json"
    if not path.exists():
        save(path,spec)
    if json.loads(path.read_text()) != json.loads(json.dumps(spec)):
        raise ValueError("Registration changed")
    ids={q["uid"] for q in spec["rows"]}
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seq={q["episode_uid"]:q["rows"] for q in map(json.loads,f) if q["episode_uid"] in ids}
    modules=common(a)
    for i,q in enumerate(spec["rows"]):
        dest=a.out/f"{i:03d}_{q['uid'].replace(':','_')}.json"
        if dest.exists():
            continue
        while True:
            if a.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                time.sleep(5)
                continue
            with a.lock.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if a.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                    continue
                z=acquire(q,master[q["uid"]],seq[q["uid"]],modules,a.gpu)
            break
        temp=dest.with_suffix(".new")
        save(temp,z)
        os.replace(temp,dest)
        print(q["uid"],z["status"],flush=True)
    save(a.out/"complete.json",dict(registered=len(ids),plan=digest(path)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("census","library","lock","out"):
        p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
