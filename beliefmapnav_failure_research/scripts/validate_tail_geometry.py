"""Measure pre-action STOP opportunity tails by CPU replay of explicitly selected failures."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

import probe_action_geometry as geometry
import probe_habitat_motion as motion
from screen_endpoints import STEP


def read_logged_steps(row):
    first, last = int(row["stdout_start_line"]), int(row["stdout_stats_line"])
    steps = []
    reached_stats = False
    with Path(row["stdout_path"]).open("rb") as f:
        for line, raw in enumerate(itertools.islice(f, first - 1, last), first):
            if line == last:
                reached_stats = raw.startswith(b"episode_stats:")
            if raw.startswith(b"Step:"):
                match = STEP.fullmatch(raw.strip())
                if not match or int(match[1]) != len(steps) or int(match[3]) not in (1, 2, 3, 4, 5):
                    raise ValueError(f"Missing, unexpected or terminal action at {row['stdout_path']}:{line}")
                steps.append((match[2].decode(), int(match[3]), line))
    if not reached_stats or not steps or len(steps) != int(row["action_print_count"]):
        raise ValueError("Incomplete historical action interval")
    return steps


def distance_query_indices(poses):
    # Habitat-Lab DistanceToGoal.update_metric caches the last position which
    # triggered a query, even if several sub-tolerance motions accumulate.
    index = 0
    indices = []
    for i, current in enumerate(poses):
        if not np.allclose(poses[index], current, atol=1e-4):
            index = i
        indices.append(index)
    return indices


def measure_window(steps, poses, distance, radius, query_indices):
    tail = []
    boundary = None
    for t in reversed(range(len(steps))):
        mode, action, line = steps[t]
        pre, post = poses[t:t + 2]
        d = distance(poses[query_indices[t]])
        item = dict(policy_step=t, mode=mode, action=action, stdout_lf_line=line,
                    replay_pre_distance_m=d, replay_post_distance_m=distance(poses[query_indices[t+1]]),
                    pre_refreshed_at_state=query_indices[t], post_refreshed_at_state=query_indices[t+1],
                    replay_base_displacement_m=float(np.linalg.norm(post - pre)))
        if d is None or d >= radius:
            boundary = item
            break
        tail.append(item)
    tail.reverse()
    complete = boundary is None or boundary["replay_pre_distance_m"] is not None
    return dict(replay_suffix=tail, preceding_step=boundary, suffix_lower_bound=len(tail),
                suffix_length=len(tail) if complete else None)


def replay(hs, row, selected, tolerance):
    stderr = Path(row["provenance_path"]).with_name("stderr.log")
    run = geometry.settings(stderr)
    flat, _ = geometry.extract_config(stderr)
    radius = float(flat["habitat.task.measurements.success.success_distance"])
    metrics = json.loads(row["metrics_json"])
    post = float(metrics["distance_to_goal"])
    pre = post + float(metrics["distance_to_goal_reward"])
    stairs = metrics["traveled_stairs"]
    if (int(row["success"]) != 0 or not 0 <= pre < radius or stairs not in (0, 1)
            or not math.isfinite(post) or radius <= 0 or not math.isfinite(radius)):
        raise ValueError("Historical failure does not meet endpoint and protocol criteria")
    if selected["stdout_path"] != row["stdout_path"] or int(selected["stats_line"]) != int(row["stdout_stats_line"]):
        raise ValueError("Historical evidence locator mismatch")
    steps = read_logged_steps(row)
    actions = [action for _, action, _ in steps]
    if (len(steps) - 1 != int(selected["final_policy_step"]) or int(selected["last_action"]) != actions[-1]
            or int(selected["final_action_line"]) != steps[-1][2]):
        raise ValueError("Selected final action does not match indexed log")
    episode, mesh, goals_key, groups, dataset_sha = geometry.episode_geometry(row, run)
    cfg, requested = motion.create_config(hs, row, episode, mesh, run, flat)
    engine = hs.Simulator(cfg)
    try:
        if engine.config.sim_cfg.create_renderer or engine.config.sim_cfg.requires_textures or not engine.pathfinder.is_loaded:
            raise ValueError("Expected a loaded navigation mesh with zero rendering")
        poses = motion.run_motion(engine, episode, actions)
        distance = geometry.distance_query(hs, engine.pathfinder, np.concatenate([g for _, _, g in groups]))
        query_indices = distance_query_indices(poses)
        end_pre, end_post = distance(poses[query_indices[-2]]), distance(poses[query_indices[-1]])
        errors = [None if v is None else v-ref for v, ref in ((end_pre, pre), (end_post, post))]
        height_range = float(np.ptp(poses[:, 1]))
        passed = all(v is not None and abs(v) < tolerance for v in errors) and (height_range > 0.9) == bool(stairs)
        turn_drifts = [float(np.linalg.norm(poses[t+1] - poses[t])) for t, a in enumerate(actions) if a in (2, 3)]
        window = measure_window(steps, poses, distance, radius, query_indices) if passed else None
        return dict(episode_uid=row["episode_uid"], target=row["target_category"],
                    status="endpoint_checks_passed" if passed else "unaligned",
                    stdout_path=row["stdout_path"], stdout_stats_line=int(row["stdout_stats_line"]),
                    logged_final_pre_distance_m=pre, logged_final_post_distance_m=post,
                    replay_final_pre_distance_m=end_pre, replay_final_post_distance_m=end_post,
                    signed_pre_error_m=errors[0], signed_post_error_m=errors[1],
                    logged_traveled_stairs=stairs, replay_height_range_m=height_range,
                    radius_m=radius, window=window, turn_count=len(turn_drifts),
                    maximum_turn_base_displacement_m=max(turn_drifts, default=None),
                    turns_displacing_over_1mm=sum(d > 0.001 for d in turn_drifts),
                    action_count=len(actions), actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
                    dataset_sha256=dataset_sha, dataset_row_sha256=row["dataset_row_sha256"], goals_key=goals_key,
                    requested_navmesh=motion.describe_mesh_settings(requested), run_config=run)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "selection", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tolerance-m", type=float, default=0.01)
    a = parser.parse_args()
    if not math.isfinite(a.tolerance_m) or not a.tolerance_m > 0:
        parser.error("Expected positive finite endpoint tolerance")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import habitat_sim as hs

    rows = geometry.read_csv(a.index)
    index = {r["episode_uid"]: r for r in rows}
    selected = geometry.read_csv(a.selection)
    ids = [s["episode_uid"] for s in selected]
    if len(rows) != len(index) or not ids or len(set(ids)) != len(ids) or not set(ids) <= index.keys():
        raise ValueError("Expected unique indexed and selected episode IDs")
    a.out.mkdir(parents=True, exist_ok=False)
    counts, lengths, censored = Counter(), [], 0
    with (a.out / "tail.jsonl").open("x", encoding="utf-8") as stream:
        for s in selected:
            uid = s["episode_uid"]
            try:
                result = replay(hs, index[uid], s, a.tolerance_m)
            except (OSError, KeyError, IndexError, TypeError, RuntimeError, ValueError, AttributeError) as exc:
                result = dict(episode_uid=uid, status="probe_failed", error=f"{type(exc).__name__}: {exc}")
            counts[result["status"]] += 1
            if result["status"] == "endpoint_checks_passed":
                if result["window"]["suffix_length"] is None:
                    censored += 1
                else:
                    lengths.append(result["window"]["suffix_length"])
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
    report = dict(selected_count=len(selected), status_counts=counts, tolerance_m=a.tolerance_m,
                  exact_suffix_count=len(lengths), censored_suffix_count=censored,
                  length_distribution=Counter(lengths), at_least_two=sum(n >= 2 for n in lengths),
                  at_least_three=sum(n >= 3 for n in lengths), max_length=max(lengths, default=None),
                  scope="Counts use only complete suffix lengths in endpoint-aligned native replay. "
                        "Intermediate distances are reconstructions. Selection is restricted to historical failures "
                        "already inside the protocol radius before the final action.",
                  python=sys.executable, habitat_sim_version=hs.__version__, habitat_sim_path=hs.__file__,
                  input_sha256={str(p): geometry.checksum(p) for p in
                                (a.index, a.selection, Path(__file__), Path(motion.__file__), Path(geometry.__file__))})
    (a.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return int(counts["probe_failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
