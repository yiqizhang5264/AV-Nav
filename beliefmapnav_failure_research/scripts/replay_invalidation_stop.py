"""Evaluate two terminal decisions on archived prefixes at the first printed near-goal invalidation."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import probe_action_geometry as geometry
import replay_full_opportunities as replay
from verify_full_opportunities import load_unique, path_efficiency, sha256


def trigger(row):
    """Use only the two pre-action events, independently of the final mode or outcome."""
    counts = [e["lf"] for e in row["events"] if e["event"] == "near_navigation_counter" and e["value"] == 21]
    resets = [e["lf"] for e in row["events"] if e["event"] == "goal_invalidation"]
    matches = [(c, r) for c in counts for r in resets if c < r < row["action_line"]]
    if len(matches) > 1:
        raise ValueError("Ambiguous invalidation in one decision")
    return list(matches[0]) if matches else None


def timeline_hits(index, native, timeline):
    seen = set()
    hits = {}
    with gzip.open(timeline, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            uid, rows = item["episode_uid"], item["rows"]
            n, source = native[uid], index[uid]
            actions = [r["action"] for r in rows]
            if (uid in seen or n["status"] != "aligned" or item["stdout_path"] != source["stdout_path"]
                    or n["actions_sha256"] != hashlib.sha256(bytes(actions)).hexdigest()
                    or int(source["success"]) != n["success"] or len(rows) != int(source["action_print_count"])
                    or [r["policy_step"] for r in rows] != list(range(len(rows)))):
                raise ValueError(f"Inconsistent archived trajectory for {uid}")
            seen.add(uid)
            events = []
            for t, row in enumerate(rows):
                lf = trigger(row)
                if lf:
                    if row["distance_m"] != n["cached_distance_trace_m"][t]:
                        raise ValueError(f"Different pre-action distances at {uid}/{t}")
                    events.append(dict(t=t, counter_lf=lf[0], invalidation_lf=lf[1], action_lf=row["action_line"],
                                       observed_action=row["action"], observed_mode=row["mode"]))
            if events:
                hits[uid] = actions, events
    if seen != index.keys() or seen != native.keys():
        raise ValueError("Cohort differs across inputs")
    return hits


def check_lines(p, event):
    want = {event["counter_lf"]: "self.navigation_steps: 21", event["invalidation_lf"]: "invalid navigation goal, explore",
            event["action_lf"]: f"Step: {event['t']} | Mode: {event['observed_mode']} | Action: {event['observed_action']}"}
    with Path(p).open("rb") as f:
        for lf, raw in enumerate(f, 1):
            if lf in want:
                cleaned = b" ".join(raw.split()).decode("utf-8")
                if cleaned != want.pop(lf):
                    raise ValueError(f"Unexpected original stdout at {p}:{lf}")
                if not want:
                    return
    raise ValueError(f"Truncated original stdout {p}")


def walk_length(poses):
    return sum(float(np.linalg.norm(b - a)) for a, b in zip(poses, poses[1:]))


def branch(hs, engines, row, native, actions, events):
    uid = row["episode_uid"]
    event = events[0]
    t = event["t"]
    check_lines(row["stdout_path"], event)
    run, flat, source = replay.run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep, mesh, key, groups, dataset_sha = geometry.episode_geometry(row, run)
    radius = float(flat["habitat.task.measurements.success.success_distance"])
    if (native["dataset_sha256"] != dataset_sha or native["goals_key"] != key or native["radius_m"] != radius
            or source["extracted_block_sha256"] != native["config_sha256"]
            or row["dataset_row_sha256"] != native["episode_row_sha256"]):
        raise ValueError(f"Different runtime/episode geometry for {uid}")
    engine = engines.get(row, ep, mesh, run, flat, native["config_sha256"])
    if max(replay.check_start(engine, ep)) > 1e-5:
        raise ValueError(f"Start state mismatch for {uid}")
    views = np.concatenate([v for _, _, v in groups])
    # The body stays in place for STOP. No hypothetical observations after STOP are needed.
    stopped_actions = actions[:t] + [0]
    poses, trace = replay.measure_motion(hs, engine, stopped_actions, views)
    error = float(np.max(np.abs(np.asarray(trace[:-1]) - native["cached_distance_trace_m"][:t+1])))
    if not (math.isfinite(error) and error < 1e-5 and np.array_equal(poses[-1], poses[-2]) and trace[-1] == trace[-2]):
        raise ValueError(f"Prefix or STOP invariance failed for {uid}")
    distance, walked = trace[-1], walk_length(poses)
    metrics = json.loads(row["metrics_json"])
    orig_succ = int(row["success"])
    if int(actions[-1] == 0 and native["replay_post_m"] < radius) != orig_succ:
        raise ValueError(f"Baseline success mismatch for {uid}")
    full_spl = path_efficiency(native["replay_start_distance_m"], native["replay_post_m"],
                               native["replay_path_length_m"], orig_succ)["spl"]
    if abs(full_spl - metrics["spl"]) > 1e-5:
        raise ValueError(f"Baseline SPL mismatch for {uid}")
    legal = int(distance < radius)
    return dict(episode_uid=uid, scene=row["scene_id"], goal=row["target_category"], radius_m=radius,
                all_trigger_events=events, step=t, stdout_path=row["stdout_path"], pre_stop_distance_m=distance,
                start_distance_m=trace[0], stop_body_xyz=poses[-1].tolist(), max_prefix_distance_error_m=error,
                actions_sha256=native["actions_sha256"], prefix_with_stop_sha256=hashlib.sha256(bytes(stopped_actions)).hexdigest(),
                original=dict(success=orig_succ, spl=metrics["spl"], steps=len(actions), path_m=native["replay_path_length_m"]),
                stop=dict(success=legal, spl=path_efficiency(trace[0], distance, walked, legal)["spl"],
                          steps=t+1, path_m=walked), goal_dataset_sha256=dataset_sha, config_sha256=native["config_sha256"])


def contrast(cases, oracle, totals):
    n = totals["episodes"]
    transitions = Counter()
    diff = Counter()
    applied = 0
    for c in cases:
        a = c["original"]
        apply = not oracle or bool(c["stop"]["success"])
        b = c["stop"] if apply else a
        applied += int(apply)
        transitions[f"{a['success']}_to_{b['success']}"] += 1
        for field in ("success", "spl", "steps", "path_m"):
            diff[field] += b[field] - a[field]
    return dict(applied=applied, transitions_within_trigger_group=transitions, total_success=totals["success"]+diff["success"],
                sr_delta_pp=100*diff["success"]/n, corpus_mean_spl=(totals["spl"]+diff["spl"])/n,
                corpus_mean_spl_delta=diff["spl"]/n, delta_total_steps=diff["steps"],
                delta_total_path_m=diff["path_m"], corpus_mean_steps_delta=diff["steps"]/n,
                corpus_mean_path_delta_m=diff["path_m"]/n)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("master", "native", "timeline", "out"):
        ap.add_argument(arg, type=Path)
    a = ap.parse_args()
    if a.out.exists() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        ap.error("Use a fresh output directory and an explicitly CPU-only environment")
    import habitat_sim as hs
    if hs.__version__.split("+")[0] != "0.2.5":
        raise ValueError(f"Unexpected Habitat-Sim {hs.__version__}")
    start = time.perf_counter()
    index, native = load_unique(a.master), load_unique(a.native)
    hits = timeline_hits(index, native, a.timeline)
    engines = replay.EngineCache(hs)
    try:
        cases = [branch(hs, engines, index[u], native[u], *hits[u]) for u in sorted(hits)]
    finally:
        engines.close()
    totals = dict(episodes=len(index), success=sum(int(r["success"]) for r in index.values()),
                  spl=sum(json.loads(r["metrics_json"])["spl"] for r in index.values()))
    report = dict(trigger="First decision with printed near_navigation_counter=21 before printed goal_invalidation. "
                          "No map-post, executed mode, geometry or outcome filter in trigger selection.",
                  population=totals["episodes"], baseline_success=totals["success"], baseline_mean_spl=totals["spl"]/len(index),
                  episodes_with_trigger=len(cases), total_triggers=sum(len(c["all_trigger_events"]) for c in cases),
                  unconditional_stop=contrast(cases, False, totals), privileged_stop_if_legal=contrast(cases, True, totals),
                  native_version=hs.__version__, interpreter=sys.executable, elapsed_s=time.perf_counter()-start,
                  source_sha256={str(p):sha256(p) for p in (a.master, a.native, a.timeline, Path(__file__),
                        Path(replay.__file__), Path(geometry.__file__), Path(replay.motion.__file__),
                        Path(__file__).with_name("verify_full_opportunities.py"))})
    a.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("triggers", cases), ("summary", report)):
        (a.out/(name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="source_sha256"}))


if __name__ == "__main__":
    main()
