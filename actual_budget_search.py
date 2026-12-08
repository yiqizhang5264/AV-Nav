"""Enumerate native Habitat locomotion before a STOP at an actual closed-loop pose."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import habitat_sim as hs
import numpy as np


def search(agent, pathfinder, views, budget, radius, stride, prune, limit):
    node = agent.scene_node
    loc, rot = node.translation, node.rotation
    goal = hs.MultiGoalShortestPath()
    goal.requested_ends = views
    endpoints = np.vstack([views, [pathfinder.snap_point(v) for v in views]])[:, [0, 2]]
    assert np.all(np.isfinite(endpoints))
    distances = {}
    recorded = [None] * (budget + 1)
    result = dict(visited=0, pruned=0, capped=False, witness=None, max_forward_xz_m=0.0,
                  elapsed_s=None, budget=budget, descent_pruning=prune,
                  pruning_stride_bound_m=stride if prune else None, stop_radius_m=radius)
    path = []
    started = time.monotonic()

    def visit(xyz, depth):
        if result["visited"] >= limit:
            result["capped"] = True
            return
        result["visited"] += 1
        key = xyz.tobytes()
        if key not in distances:
            goal.requested_start = xyz
            d = float(goal.geodesic_distance) if pathfinder.find_path(goal) else float("inf")
            planar = float(np.linalg.norm(endpoints - xyz[[0, 2]], axis=1).min())
            distances[key] = (d, planar)
        d, planar = distances[key]
        if depth == 0:
            result.update(root_xyz=xyz.tolist(), root_legal_geodesic_m=d, root_horizontal_lower_m=planar)
        previous = recorded[depth]
        if previous is None or d < previous["geodesic_m"]:
            recorded[depth] = dict(geodesic_m=d, xyz=xyz.tolist(), actions=path.copy())
        if d < radius:
            result["witness"] = path + [0]
            return
        if prune and planar > radius + (budget - depth) * stride + .002:
            result["pruned"] += 1
            return
        if depth == budget:
            return
        parent_rot, parent_loc = node.rotation, node.translation
        for cmd in (1, 2, 3):
            node.rotation, node.translation = parent_rot, parent_loc
            agent.act(cmd)
            pos = np.asarray(node.translation, dtype=np.float32).copy()
            delta = float(np.linalg.norm(pos[[0, 2]] - xyz[[0, 2]]))
            if cmd == 1:
                result["max_forward_xz_m"] = max(result["max_forward_xz_m"], delta)
                if prune and delta > stride:
                    raise RuntimeError(f"Native horizontal motion exceeds pruning bound ({delta}, {stride})")
            elif delta != 0:
                raise RuntimeError("A native rotation translated the body")
            path.append(cmd)
            visit(pos, depth + 1)
            path.pop()
            if result["witness"] is not None or result["capped"]:
                return

    try:
        visit(np.asarray(loc, dtype=np.float32).copy(), 0)
    finally:
        node.rotation, node.translation = rot, loc
    result.update(by_depth=recorded, distinct_xyz=len(distances), elapsed_s=time.monotonic()-started)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "arm", "lineage", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "scripts"))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from probe_aa_source_instances import policy_pose
    from replay_full_opportunities import check_start, run_config

    rows = [json.loads(l) for l in (args.arm / "fork.jsonl").read_text().splitlines()]
    actions = [r for r in rows if r["event"] == "action"]
    lineage = json.loads(args.lineage.read_text())
    assert geo.checksum(args.arm / "fork.jsonl") == lineage["fork_sha"] and len(actions) == 500
    with (args.root / "data/episode_master_index.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["episode_uid"] == lineage["uid"])
    run, flat, _ = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep, mesh, _, groups, ds_sha = geo.episode_geometry(row, run)
    views = np.concatenate([g[2] for g in groups]).astype(np.float32)
    radius = flat["habitat.task.measurements.success.success_distance"]
    cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
    engine = hs.Simulator(cfg)
    try:
        for start, prune in [(489, False), (481, True), (482, True), (478, True)]:
            assert max(check_start(engine, ep)) < 1e-5
            agent = engine.get_agent(0)
            for event in actions[:start]:
                if event["applied"] in (1, 2, 3):
                    agent.act(event["applied"])
            err = float(np.linalg.norm(policy_pose(ep, agent.get_state().position)[:2] - actions[start]["robot_xy"]))
            assert err < 3e-5
            result = search(agent, engine.pathfinder, views, 499 - start, radius,
                            run["forward_m"] + .01, prune, 600000)
            result.update(uid=lineage["uid"], root_t=start, fork_sha=lineage["fork_sha"],
                          dataset_sha256=ds_sha, checked_xy_error_m=err, instance_ids=[int(g[1]) for g in groups],
                          configured_forward_m=run["forward_m"])
            out = args.out / f"standing_stop_budget_{start}.json"
            with out.open("x") as f:
                json.dump(result, f, indent=1, allow_nan=False)
            print(start, result["visited"], result["capped"], result["root_horizontal_lower_m"],
                  result["witness"], min(v["geodesic_m"] for v in result["by_depth"] if v), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
