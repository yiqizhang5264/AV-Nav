"""Measure approach to the same held waypoint before the first count-21 revocation."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import revocation_branches as rb


# Fixed before extracting the cohort features. No validation-scene fitting.
WINDOW_ACTIONS = 4
MIN_PROGRESS_M = 0.10
MAX_AIM_DRIFT_M = 0.20


def logged_polar(row):
    values = {}
    for name in ("goal_xy_m", "origin_theta_rad"):
        matches = [e for e in row["events"] if e["event"] == name]
        if len(matches) != 1:
            raise ValueError((row["policy_step"], name, matches))
        values[name] = matches[0]["value"]
    return values["goal_xy_m"], values["origin_theta_rad"]


def measure(index, reference, log, previous, cache):
    uid, t = previous["uid"], previous["t"]
    start = t - WINDOW_ACTIONS
    rows = log["rows"]
    actions = [r["action"] for r in rows]
    if not rb.trigger(rows[t]) or log["stdout_path"] != index["stdout_path"]:
        raise ValueError(f"Incorrect decision anchor or log for {uid}")
    sim, ep, views, _ = rb.native_setup(index, reference, cache, actions)
    if max(rb.replay.check_start(sim, ep)) > 1e-5:
        raise ValueError(f"Bad starting pose for {uid}")
    _, prefix_distances = rb.replay.measure_motion(rb.hs, sim, actions[:start], views)
    if not np.allclose(prefix_distances, reference["cached_distance_trace_m"][:start+1], atol=1e-4, rtol=0):
        raise ValueError(f"Prefix playback mismatch for {uid}")
    agent = sim.get_agent(0)
    positions, aims = [], []
    for step in range(start, t):
        row = rows[step]
        if row["mode"] != "navigate" or row["action"] not in (1, 2, 3) or row["policy_step"] != step:
            raise ValueError(f"Unsupported decision window at {uid} / {step}")
        state = agent.get_state()
        positions.append(np.asarray(state.position, dtype=np.float64)[[0, 2]])
        yaw = 2 * math.atan2(state.rotation.y, state.rotation.w)
        rho, theta = logged_polar(row)
        aims.append(rb.terminal_geo.implied_aim_xz(state.position, yaw, rho, theta))
        agent.act(row["action"])
    positions.append(np.asarray(agent.get_state().position, dtype=np.float64)[[0, 2]])
    aim = aims[-1]
    if not np.allclose(aim, previous["selected_old_aim_xz"], rtol=0, atol=1e-4):
        raise ValueError(f"Old online waypoint disagrees with previous experiment for {uid}")
    matched_root = np.asarray(previous["controls"]["immediate_stop"]["terminal_xyz"])[[0, 2]]
    if not np.allclose(positions[-1], matched_root, atol=1e-4, rtol=0):
        raise ValueError(f"Decision pose mismatch for {uid}")
    distances = np.linalg.norm(np.asarray(positions) - aim, axis=1)
    drift = float(np.linalg.norm(np.asarray(aims) - aim, axis=1).max())
    progress = float(distances[0] - distances[-1])
    return dict(uid=uid, t=t, window_start=start, actions=actions[start:t],
                log=log["stdout_path"], decision_line=rows[t]["action_line"],
                selected_aims_xz=np.asarray(aims).tolist(), robot_xz=np.asarray(positions).tolist(),
                distance_to_held_aim_m=distances.tolist(), progress_m=progress, max_aim_drift_m=drift,
                eligible=progress > MIN_PROGRESS_M and drift <= MAX_AIM_DRIFT_M,
                historical_actions_sha256=hashlib.sha256(bytes(actions)).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "branches", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not rb.hs.__version__.startswith("0.2.5"):
        raise ValueError("Expected CPU-only Habitat-Sim 0.2.5")
    index = rb.load_unique(args.study / "data/episode_master_index.csv")
    native = rb.load_unique(args.study / "diagnostics/full_opportunities_01/episodes.jsonl")
    with args.branches.open(encoding="utf-8") as f:
        archived = [json.loads(line) for line in f]
    branches = {r["uid"]: r for r in archived}
    if len(branches) != 89 or len(branches) != len(archived):
        raise ValueError("Unexpected archived branch cohort")
    cache = rb.replay.EngineCache(rb.hs)
    result = {}
    try:
        with gzip.open(args.study / "diagnostics/module_events_02/timeline.jsonl.gz", "rt") as f:
            for line in f:
                log = json.loads(line)
                uid = log["episode_uid"]
                if uid in branches:
                    if uid in result:
                        raise ValueError(f"Duplicate log {uid}")
                    result[uid] = measure(index[uid], native[uid], log, branches[uid], cache)
    finally:
        cache.close()
    if result.keys() != branches.keys():
        raise ValueError("Missing matched decision windows")
    with args.out.open("x", encoding="utf-8") as f:
        for uid in sorted(result):
            f.write(json.dumps(result[uid], allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
