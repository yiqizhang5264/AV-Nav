"""Join a recorded gate trajectory to per-instance legal-stop geometry and previously verified semantic pixels."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

import probe_action_geometry as geo
from audit_aa_candidate_sources import verify_mask
from build_episode_index import checksum
from probe_aa_source_instances import policy_pose
from replay_full_opportunities import EngineCache, check_start, measure_motion, opportunities, run_config
from report_closed_loop_gate import check, historical, read_json
from screen_endpoints import STEP


def rows_at(path, through=None):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n") and through is not None:
                break
            row = json.loads(line)
            if through is not None and row.get("t",-1) > through:
                break
            yield row


def grouped_distance(hs, finder, poses, views):
    path = hs.MultiGoalShortestPath()
    path.requested_ends = views
    previous = None
    result = []
    for pose in poses:
        if previous is None or not np.allclose(previous,pose,atol=1e-4):
            path.requested_start = pose
            finder.find_path(path)
            value = float(path.geodesic_distance)
            value = value if math.isfinite(value) and value >= 0 else None
            previous = pose
        result.append(value)
    return result


def source_evidence(old, episode_id, fresh, directory):
    history_dir = old/"paired_02"/f"ep{episode_id}_L"
    h = list(rows_at(history_dir/"observer.jsonl"))
    semantic = read_json(old/f"semantic{episode_id}.json")
    point = read_json(old/f"point{episode_id}.json")
    check(h[0]["uid"] == fresh[0]["uid"] == semantic["uid"] == point["uid"] and
          semantic["goal_mapping"]["aligned"] and semantic["RGB_semantic_same_pose_checked"] and
          semantic["source_trace_sha256"] == point["L_trace_sha256"] == checksum(history_dir/"observer.jsonl") and
          point["prior_pixel_report_sha256"] == checksum(old/f"semantic{episode_id}.json"), "Semantics reference mismatch")
    known = {r["step"]:r for r in semantic["results"] if not r["reasons"]}
    supports = {}
    prefix_same = True
    for t,row in enumerate(fresh[1:]):
        old_row = h[t+1] if t+1 < len(h) else None
        for event in row["events"]:
            if event["kind"] != "mask":
                continue
            v = row["views"][event["camera"]]
            src = {"id":event["source"],"source_t":t,"transferred_mask":False}
            supports[event["source"]] = src
            prior = known.get(t)
            if (not prefix_same or old_row is None or not prior or event["camera"]!=0 or
                    v.get("rgb_sha256") != prior["rgb_sha256"] or event["mask"]["binary_sha256"] != prior["mask_sha256"] or
                    not np.allclose([*v["camera_xyz"][:2],v["gps_body_height"]],prior["recorded_pose"],atol=1e-5,rtol=0)):
                continue
            if not verify_mask(directory/"observer.jsonl.masks",event["mask"],event["pixels"]):
                raise ValueError(f"Fresh source mask checksum mismatch at {t}")
            src.update(transferred_mask=True, mask_sha256=prior["mask_sha256"],rgb_sha256=prior["rgb_sha256"],
                       legal_mask_fraction=prior["overlap"]["legal_fraction_of_mask"],
                       instance_pixels={str(i["id"]):i["mask_intersection"] for i in prior["overlap"]["by_instance"]})
        prefix_same = prefix_same and old_row is not None and row["action"] == old_row["action"]
    return supports, point


def flagged_events(gate, rows, complete):
    by_t = defaultdict(list)
    for e in gate:
        if e["kind"] == "insert":
            by_t[e["t"]].append("insert")
        if e["kind"] == "spatial_gate":
            by_t[e["t"]].append("first_eligible" if e["first_eligible"] else "spatial_hit")
    if complete:
        by_t[len(rows)-1].append("terminal")
    return by_t


def point_identity(sources, lookup, point, t):
    provenance = lookup["source"]
    evidence = [sources[src] for src in provenance["source_ids"]] if provenance else []
    xyz = point["recorded_point_xyz"]
    exact = None
    if (len(evidence)==1 and evidence[0]["transferred_mask"] and evidence[0]["source_t"] == point["source_step"] and
            t == point["cancel_step"] and not point["reasons"] and point["legal_instance"] and
            point["mask_sha256"] == evidence[0]["mask_sha256"] and point["source_rgb_sha256"] == evidence[0]["rgb_sha256"] and
            lookup["goal"] == xyz[:2] and provenance["z_range"] == [xyz[2],xyz[2]]):
        exact = {"semantic_id":point["semantic_id"], "source_pixel":point["pixel"], "method":"same validated source and rounded XYZ"}
    return evidence,exact


def exits_after_gate(first,radius,distances,poses,steps):
    if first is None:
        return None
    inside = [d < radius for d in distances]
    moves = np.linalg.norm(np.diff(poses,axis=0),axis=1)
    switches = []
    for t in range(first,len(steps)):
        if inside[t]!=inside[t+1]:
            switches.append(dict(t=t,from_inside=inside[t],to_inside=inside[t+1],mode=steps[t]["mode"],
                    action=steps[t]["action"],body_displacement_m=float(moves[t]),pre_m=distances[t],post_m=distances[t+1],
                    path_since_gate_m=float(moves[first:t+1].sum(dtype=np.float64))))
    return dict(pre_gate_state_legal=inside[first],legal_decisions_from_gate=sum(inside[first:-1]),
                observed_decisions_from_gate=len(steps)-first,changes=switches,
                path_from_gate_m=float(moves[first:].sum(dtype=np.float64)))


def audit(root, directory, through):
    launch = read_json(directory/"launch.json")
    sel = read_json(directory/"selected.json")
    uid, arm = launch["uid"], launch["arm"]
    check(uid in {"bxsVRursffK:83","bxsVRursffK:56"} and arm in ("control","treatment") and sel["uid"] == uid,
          "Unexpected arm or UID")
    master,native = historical(root,{uid})
    row, ref = master[uid],native[uid]
    fresh = list(rows_at(directory/"observer.jsonl",through))
    obs = fresh[1:]
    actions = [r["action"] for r in obs]
    n = len(actions)
    check(fresh[0]["uid"] == uid and [r["t"] for r in obs] == list(range(n)) and
          n > 0 and (through is None or n == through+1), "Requested full decision prefix is unavailable")
    issued = []
    with (directory/"stdout.log").open("rb") as stream:
        for line in stream:
            m = STEP.fullmatch(line.strip())
            if m:
                check(int(m[1]) == len(issued), "Non-contiguous stdout")
                issued.append((m[2].decode(),int(m[3])))
                if through is not None and len(issued) == n:
                    break
    check(issued == [(r["mode"],r["action"]) for r in obs], "Actions/modes disagree between logs")
    gate = list(rows_at(directory/"gate.jsonl",through))
    check(gate[0]["uid"] == uid and gate[0]["arm"] == arm, "Gate stream identity mismatch")
    final = through is None
    if final:
        validated = read_json(directory/"validated.json")
        check(validated["uid"] == uid and validated["steps"] == n and validated["stdout_sha256"] == checksum(directory/"stdout.log")
              and gate[-1]["kind"] == "close" and gate[-1]["completed"], "Arm not complete")
    sim = Path(read_json(root/"diagnostics/full_opportunities_01/run.json")["habitat_sim_path"]).resolve()
    check(Path(sel["package_origins"]["habitat_sim"]).resolve() == sim, "Simulator origin mismatch")
    sys.path.insert(0,str(sim.parent.parent))
    import habitat_sim as hs
    check(Path(hs.__file__).resolve() == sim and hs.__version__.split("+")[0] == "0.2.5", "Wrong active simulator")
    run,flat,block = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,goals,dataset_sha = geo.episode_geometry(row,run)
    check(sel["episode_sha256"] == row["dataset_row_sha256"] and sel["dataset_sha256"] == dataset_sha == ref["dataset_sha256"] and
          key == sel["goals_key"] and sel["config_block_sha256"] == block["extracted_block_sha256"] == ref["config_sha256"] and
          list(ep["start_position"]) == sel["start_position"] and list(ep["start_rotation"]) == sel["start_rotation"],
          "Dataset, goals, start or runtime mismatch")
    radius = float(flat["habitat.task.measurements.success.success_distance"])
    entries = geo.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][key]
    centers = {str(item["object_id"]):policy_pose(ep,item["position"])[:2] for item in entries}
    engines = EngineCache(hs)
    try:
        engine = engines.get(row,ep,mesh,run,flat,ref["config_sha256"])
        check(max(check_start(engine,ep)) < 1e-5, "Replayed start pose mismatch")
        poses,all_dist = measure_motion(hs,engine,actions,np.concatenate([v for _,_,v in goals]))
        per_id = {str(oid):grouped_distance(hs,engine.pathfinder,poses,views) for _,oid,views in goals}
    finally:
        engines.close()
    pose_error = max(np.linalg.norm(policy_pose(ep,p)[:2]-r["xy"]) for p,r in zip(poses,obs))
    check(pose_error < 1e-4,"Replay differs from recorded body positions")
    opportunities_all = opportunities(all_dist,actions,radius)
    if final:
        check((actions[-1] == 0 and all_dist[-1] < radius) == bool(validated["success"]), "Replayed STOP label differs")
        from build_episode_index import results
        metrics = results(directory/"final_result.txt")[0]["metrics"]
        check(abs(all_dist[-1]-metrics["distance_to_goal"]) < 1e-4, "Replayed endpoint differs")
    old = root/"experiments/aa_wave1_20261203_01"
    sources,point = source_evidence(old,uid.split(":")[1],fresh,directory)
    first = next((e["t"] for e in gate if e.get("first_eligible")),None)
    by_t = flagged_events(gate,obs,final)
    checkpoints = []
    for t,labels in sorted(by_t.items()):
        o = obs[t]
        lookups = [e for e in o["events"] if e["kind"]=="lookup"]
        check(len(lookups)==1, "Expected a single selected candidate lookup")
        lookup = lookups[0]
        support,actual_point = point_identity(sources,lookup,point,t)
        target = lookup["goal"]
        per = {oid:ds[t] for oid,ds in per_id.items()}
        minimum = min(d for d in per.values() if d is not None)
        centers_xy = None if target is None else {oid:float(np.linalg.norm(c-target)) for oid,c in centers.items()}
        checkpoints.append(dict(t=t,labels=labels,action=actions[t],goal_xy=target,
               body_xy=o["xy"],floor=o["floor"],pre_protocol_m=all_dist[t],post_protocol_m=all_dist[t+1],
               hypothetical_stop_legal=all_dist[t] < radius, per_instance_viewpoint_geodesic_m=per,
               min_individual_minus_protocol_m=minimum-all_dist[t],xy_to_object_center_m=centers_xy,
               sources=support,verified_selected_point=actual_point))
    after = [c for c in checkpoints if first is not None and c["t"]>first and "spatial_hit" in c["labels"]]
    return dict(uid=uid,arm=arm,complete=final,steps=n,radius_m=radius,actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
             max_replayed_body_xy_error_m=float(pose_error),first_eligible=first,rehits=len(after),
             rehits_inside=sum(c["hypothetical_stop_legal"] for c in after),
             transitions_from_gate=exits_after_gate(first,radius,all_dist,poses,obs),
             legal_decision_intervals=opportunities_all["intervals"],checkpoints=checkpoints,
             legal_instances={str(oid):len(v) for _,oid,v in goals},
             old_semantic_sha256=checksum(old/f"semantic{uid.split(':')[1]}.json"),
             old_point_sha256=checksum(old/f"point{uid.split(':')[1]}.json"),
             scope="Distances to legal viewpoint sets evaluate body location. Candidate-to-center XY is descriptive and ignores height. "
                   "Semantic mask overlap transfers only for identical evidence. Point identity requires the previously validated exact source.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("arm",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--through",type=int,help="Inspect completed decisions up to and including this index, with no endpoint claim.")
    a=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report=audit(a.root,a.arm,a.through)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("checkpoints","scope")}))
