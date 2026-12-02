"""Reconstruct the last pre-action Habitat distance from contemporaneous measurements."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("configs", type=Path, help="runtime_summary.py config_summary.json")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    config = json.loads(a.configs.read_text())["attempts"]
    thresholds = {r["navigation_parameters"]["habitat.task.measurements.success.success_distance"] for r in config}
    modes = {r["navigation_parameters"]["habitat.task.measurements.distance_to_goal.distance_to"] for r in config}
    if len(thresholds) != 1 or modes != {"VIEW_POINTS"}:
        raise ValueError("Inspect mixed or unsupported success protocols")
    radius = thresholds.pop()
    index = rows(a.index)
    observations = rows(a.observations)
    lookup = {r["episode_uid"]:r for r in observations}
    if len(index) != len(lookup) or len(lookup) != len(observations) or {r["episode_uid"] for r in index} != lookup.keys():
        raise ValueError("Index/observations identity mismatch")
    events, checks, exposure = [], Counter(), defaultdict(Counter)
    max_stationary_delta = 0
    for r in index:
        uid = r["episode_uid"]
        o = lookup[uid]
        m = json.loads(r["metrics_json"])
        post = m["distance_to_goal"]
        delta = m["distance_to_goal_reward"]
        pre = post + delta
        success = int(r["success"])
        action = int(o["final_action"])
        if not math.isfinite(pre) or pre < -1e-7 or float(o["terminal_env_distance_m"]) != post or int(o["success"]) != success:
            raise ValueError(f"Measurement mismatch at {uid}")
        if action == 0 and bool(success) != (post < radius):
            raise ValueError(f"STOP and success threshold disagree at {uid}")
        if action in (0, 2, 3, 4, 5):
            max_stationary_delta = max(max_stationary_delta, abs(delta))
        checks["successful_stops_with_both_distances_inside"] += bool(success and action == 0 and pre < radius and post < radius)
        checks["failure_stop_outside"] += bool(not success and action == 0 and post >= radius)
        checks["last_move_entered_radius"] += bool(not success and pre >= radius and post < radius)
        for field in ("stair_approach_steps", "map_positive_stair_approach_steps"):
            exposure[success][field] += int(o[field])
        if not success and action != 0 and pre < radius:
            events.append(dict(episode_uid=uid, target=r["target_category"], policy_step=int(o["actions"])-1,
                               pre_action_distance_m=pre, action=action, final_mode=o["final_mode"],
                               distance_to_goal_reward=delta, post_action_distance_m=post, exited_radius=post>=radius,
                               stdout_path=o["stdout_path"], stats_line=o["stats_line"], final_result=r["final_result_path"],
                               first_result_line=r["result_start_line"]))
    distances = [r["pre_action_distance_m"] for r in events]
    summary = dict(threshold_m=radius, episode_count=len(index), missed_final_opportunity=len(events),
                   exited_radius=sum(r["exited_radius"] for r in events),
                   pre_distance_range_m=[min(distances),max(distances)] if distances else [],
                   action_counts=dict(Counter(r["action"] for r in events)),
                   max_abs_final_distance_reward_for_nontranslating_action=max_stationary_delta,
                   checks=dict(checks), stair_step_exposures=exposure,
                   input_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in [a.index,a.observations,a.configs]})
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"windows.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=("episode_uid","target","policy_step","pre_action_distance_m","action",
                                            "final_mode","distance_to_goal_reward","post_action_distance_m","exited_radius",
                                            "stdout_path","stats_line","final_result","first_result_line"))
        writer.writeheader()
        writer.writerows(events)
    with (a.out/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
