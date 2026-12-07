"""Audit a named cohort at original Habitat poses and branch the final STOP using native controls.

Requires archived master/config/goals, diagnostic scripts on PYTHONPATH and Habitat-Sim 0.2.5.
All t values are zero-based decision steps. The first-legal STOP is a privileged fixed-path comparison.
The local oracle inspects true geodesic distance and is not a policy executable on the robot.
"""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import habitat_sim as hs
import audit_terminal_goal_geometry as terminal_geo
import probe_action_geometry as geo
import replay_full_opportunities as replay
from verify_full_opportunities import load_unique, path_efficiency, sha256


def match_controls(index, terminals, bad):
    pools = {}
    for uid in bad:
        row = index[uid]
        pools[uid] = [u for u, r in index.items() if r["success"] == "1" and r["scene_id"] == row["scene_id"]
                      and r["target_category"] == row["target_category"]
                      and terminals[u]["L2_terminal_branch"] == terminals[uid]["L2_terminal_branch"]]
    taken = set()
    pairs = []
    for uid in sorted(bad, key=lambda u: (len(pools[u]), u)):
        row = index[uid]
        def cost(u):
            r = index[u]
            return (r["policy_sha256"] != row["policy_sha256"], r["stdout_path"] != row["stdout_path"],
                    u in taken, abs(float(r["initial_geodesic_distance"]) - float(row["initial_geodesic_distance"])), u)
        ctl = min(pools[uid], key=cost, default=None)
        if ctl:
            taken.add(ctl)
        pairs.append(dict(failure=uid, control=ctl, pool=len(pools[uid]),
                          same_policy=(index[ctl]["policy_sha256"] == row["policy_sha256"]) if ctl else None,
                          same_attempt=(index[ctl]["stdout_path"] == row["stdout_path"]) if ctl else None,
                          start_gap_m=cost(ctl)[3] if ctl else None))
    return pairs


def geodesic(engine, views):
    path = hs.MultiGoalShortestPath()
    path.requested_ends = views
    def measure(point):
        path.requested_start = np.array(point, dtype=np.float32)
        engine.pathfinder.find_path(path)
        value = float(path.geodesic_distance)
        if not math.isfinite(value):
            raise ValueError("No finite native path from a reachable body state")
        return value
    return measure


def bounded_search(engine, views, budget, radius):
    """Level-order native actions. State memoization at ~0.1mm, bounded translations/depth."""
    agent = engine.get_agent(0)
    initial = agent.get_state()
    distance = geodesic(engine, views)
    d0 = distance(initial.position)
    frontier = deque([(initial, (), 0)])
    visited = set()
    queries = 0
    best = d0
    while frontier:
        state, actions, translations = frontier.popleft()
        q = state.rotation
        yaw_bin = round((2*math.atan2(q.y, q.w) % (2*math.pi))/(math.pi/6)) % 12
        memo = (*np.round(state.position, 4).tolist(), yaw_bin, translations)
        if memo in visited:
            continue
        visited.add(memo)
        if not actions or actions[-1] == 1:
            d = distance(state.position)
            queries += 1
            best = min(best, d)
            if d < radius:
                return list(actions), dict(visited=len(visited), queries=queries, best_m=best)
        if len(actions) >= budget:
            continue
        for control in (1, 2, 3):
            if control == 1 and translations == 4:
                continue
            agent.set_state(state, reset_sensors=False)
            agent.act(control)
            after = agent.get_state()
            if control == 1 and np.array_equal(after.position, state.position):
                continue
            frontier.append((after, actions+(control,), translations+int(control == 1)))
    return None, dict(visited=len(visited), queries=queries, best_m=best)


def spl(start, distance, length, success):
    return path_efficiency(start, distance, length, int(success))["spl"]


def branch_run(engine, ep, actions, native_views, native_prefix, prefix_steps, prefix_sha, radius):
    """Re-execute the full prefix and chosen suffix without branch resets or pose jumps."""
    if max(replay.check_start(engine, ep)) > 1e-5:
        raise ValueError("Native episode-start placement mismatch")
    if hashlib.sha256(bytes(actions[:prefix_steps])).hexdigest() != prefix_sha:
        raise ValueError("A branch changed the original prefix")
    poses, ds = replay.measure_motion(hs, engine, actions, native_views)
    if float(np.max(np.abs(np.array(ds[:prefix_steps+1])-native_prefix))) >= 1e-4:
        raise ValueError("Executed branch diverges before terminal decision")
    length = sum(float(np.linalg.norm(q-p)) for p,q in zip(poses[:-1], poses[1:]))
    if actions[-1] != 0 or not np.array_equal(poses[-1], poses[-2]):
        raise ValueError("Branch did not terminate with a stationary STOP")
    success = int(ds[-1] < radius)
    return dict(actions_after_prefix=actions[prefix_steps:], steps=len(actions), path_m=length, success=success,
                spl=spl(ds[0], ds[-1], length, success), final_distance_m=ds[-1],
                terminal_xyz=poses[-1].tolist(), action_sha256=hashlib.sha256(bytes(actions)).hexdigest())


def inspect(row, records, terminal, historical, polar, engines, pose_stream):
    uid = row["episode_uid"]
    actions = [a for _, a, _ in records]
    digest = hashlib.sha256(bytes(actions)).hexdigest()
    run, flat, source = replay.run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep, mesh, key, groups, data_digest = geo.episode_geometry(row, run)
    if (digest != historical["actions_sha256"] or historical["status"] != "aligned" or
        historical["dataset_sha256"] != data_digest or historical["config_sha256"] != source["extracted_block_sha256"] or
        historical["episode_row_sha256"] != row["dataset_row_sha256"]):
        raise ValueError(f"{uid}: historical action/config/episode hash mismatch")
    views = np.concatenate([v for _,_,v in groups]).astype(np.float32)
    engine = engines.get(row, ep, mesh, run, flat, historical["config_sha256"])
    if max(replay.check_start(engine, ep)) > 1e-5:
        raise ValueError("Misaligned episode start")
    poses, ds = replay.measure_motion(hs, engine, actions, views)
    err = float(np.max(np.abs(np.asarray(ds)-historical["cached_distance_trace_m"])))
    radius = float(flat["habitat.task.measurements.success.success_distance"])
    budget = int(flat["habitat.environment.max_episode_steps"])
    lengths = np.concatenate(([0.], np.cumsum([np.linalg.norm(q-p) for p,q in zip(poses[:-1],poses[1:])],dtype=float)))
    original = dict(success=int(actions[-1]==0 and ds[-1]<radius), spl=float(json.loads(row["metrics_json"])["spl"]),
                    steps=len(actions), path_m=float(lengths[-1]), final_distance_m=ds[-1], final_action=int(actions[-1]))
    measured_spl=spl(ds[0],ds[-1],lengths[-1],original["success"])
    if err>=1e-4 or int(row["success"])!=original["success"] or abs(measured_spl-original["spl"])>=1e-5:
        raise ValueError(f"{uid}: original metric/control mismatch")
    delta=np.diff(poses.astype(np.float64),axis=0)
    xz=np.linalg.norm(delta[:,[0,2]],axis=1)
    pose_stream.write(json.dumps(dict(uid=uid, frame="Habitat World XYZ, metres; Y up; N+1 poses",
                 xyz=np.round(poses.astype(np.float64),5).tolist(),actions=actions,
                 distance_to_legal_m=np.round(ds,5).tolist()),separators=(",",":"))+"\n")
    inside=[i for i,d in enumerate(ds[:-1]) if d<radius]
    best=int(np.argmin(ds[:-1]))
    out=dict(uid=uid, source=row["stdout_path"], original=original, t_closest=best, closest_m=ds[best],
             closest_lf=records[best][2], protocol_radius_m=radius, first_legal_stop=None, initial_m=ds[0],
             ref_trace_max_error_m=err, actions_sha256=digest, config_sha256=historical["config_sha256"],
             dataset_sha256=data_digest, historical_policy_sha256=row["policy_sha256"], first_legal_t=inside[0] if inside else None)
    moved=[i for i,a in enumerate(actions) if a==1]
    out["motion"]=dict(forward=len(moved), forward_below_1cm=[i for i in moved if np.linalg.norm(delta[i])<.01],
             max_horizontal_m=float(xz.max()), max_horizontal_t=int(xz.argmax()), 
             max_vertical_m=float(np.abs(delta[:,1]).max()), height_range_m=float(np.ptp(poses[:,1])))
    if inside:
        t=inside[0]
        out["first_legal_stop"]=dict(t=t,steps=t+1,path_m=float(lengths[t]), distance_m=ds[t], success=1,
                            original_mode=records[t][0], original_act=actions[t], stdout_lf=records[t][2],
                            spl=spl(ds[0],ds[t],lengths[t],1), intervals=historical["opportunities"]["intervals"])
    if polar is None:
        return out
    # Reuse the audited bearing/range reconstruction. This leaves the simulator at original STOP.
    out["terminal_goal"]=terminal_geo.details(hs,engines,row,terminal,historical,polar,records)
    measure=geodesic(engine,views)
    if abs(measure(poses[-1])-ds[-1])>1e-4:
        raise ValueError("Fresh multi-goal geometry disagrees at branch root")
    t=len(actions)-1
    search_budget=min(7, budget-t-1)
    if t<0 or search_budget<0 or actions[-1]!=0:
        raise ValueError("Terminal branch requires original STOP within budget")
    oracle, metadata = bounded_search(engine,views,search_budget,radius)
    prefix_sha=hashlib.sha256(bytes(actions[:t])).hexdigest()
    # Preserve the historical STOP if no tested privileged suffix qualifies; include one unconditional online foil.
    branches=dict(oracle_stop_or_approach=(oracle or [])+[0],blind_forward_stop=[1,0] if budget-t>=2 else [0])
    out.update(oracle_found=oracle is not None, search=metadata, search_motion_budget=search_budget,
               max_forward_attempts=4, branches={})
    for name,suffix in branches.items():
        result=branch_run(engine,ep,actions[:t]+suffix,views,ds[:t+1],t,prefix_sha,radius)
        if name=="oracle_stop_or_approach" and result["success"]!=int(oracle is not None):
            raise ValueError("Oracle suffix fails direct native replay")
        out["branches"][name]=result
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "selection", "out"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or not hs.__version__.startswith("0.2.5"):
        raise RuntimeError("Expected CPU-only Habitat-Sim 0.2.5")
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    index=load_unique(args.study/"data/episode_master_index.csv")
    terminals=load_unique(args.study/"diagnostics/stage_c_terminal_01/terminal_evidence.csv")
    native=load_unique(args.study/"diagnostics/full_opportunities_01/episodes.jsonl")
    selected_records=json.loads(args.selection.read_text(encoding="utf-8-sig"))
    selected={r["uid"]:r["label"] for r in selected_records}
    if len(selected)!=len(selected_records) or not selected or any(index[u]["failure_reason"]!=s for u,s in selected.items()):
        raise ValueError("Video selection and archived terminal failure disagree")
    bad={u for u,s in selected.items() if s=="bad_stop_true_positive"}
    pairs=match_controls(index,terminals,bad)
    branch_set=bad|{pair["control"] for pair in pairs if pair["control"]}
    polar=terminal_geo.read_polar_records({u:terminals[u] for u in branch_set})
    engines=replay.EngineCache(hs)
    try:
        with (args.out/"episodes.jsonl").open("x",encoding="utf-8") as f, gzip.open(
                args.out/"poses.jsonl.gz","xt",encoding="utf-8",compresslevel=6) as pose_stream:
            for row,records,err in replay.grouped_steps([index[u] for u in sorted(set(selected)|branch_set)]):
                if err:
                    raise ValueError(err)
                u=row["episode_uid"]
                r=inspect(row,records,terminals[u],native[u],polar.get(u),engines,pose_stream)
                r["group"]=selected.get(u,"matched_success")
                f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
                f.flush()
    finally:
        engines.close()
    rows=[json.loads(l) for l in (args.out/"episodes.jsonl").read_text().splitlines()]
    summary={}
    for group in sorted({r["group"] for r in rows}):
        items=[r for r in rows if r["group"]==group]
        reached=[r for r in items if r["first_legal_stop"]]
        entry=dict(n=len(items), first_legal_n=len(reached), original_spl=float(np.mean([r["original"]["spl"] for r in items])),
                   first_legal_or_original_spl=float(np.mean([(r["first_legal_stop"] or r["original"])["spl"] for r in items])))
        if "branches" in items[0]:
            for branch in items[0]["branches"]:
                bs=[r["branches"][branch] for r in items]
                entry[branch]=dict(success=sum(b["success"] for b in bs),mean_spl=float(np.mean([b["spl"] for b in bs])),
                      delta_steps=sum(b["steps"]-r["original"]["steps"] for r,b in zip(items,bs)),
                      delta_path_m=sum(b["path_m"]-r["original"]["path_m"] for r,b in zip(items,bs)))
        summary[group]=entry
    report=dict(summary=summary,pairs=pairs,seconds=time.monotonic()-start,habitat_version=hs.__version__,
                python=sys.executable,host=os.uname().nodename,original_stats_match_all=True,
                max_trace_error_m=max(r["ref_trace_max_error_m"] for r in rows),
                sha256={str(f):sha256(f) for f in [args.selection,Path(__file__),Path(geo.__file__),
                     Path(terminal_geo.__file__),Path(replay.__file__),args.out/"episodes.jsonl"]})
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    main()
