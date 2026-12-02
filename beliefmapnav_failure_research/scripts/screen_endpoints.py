"""Extract observable action/terminal events. A positive screen is not a causal label."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


STEP = re.compile(rb"Step: (\d+) \| Mode: ([\w-]+) \| Action: (\d+)")
PRESENCE = re.compile(rb"^have the target object\?\s+True\s*$")


def write_rows(path, records):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def scan(path, rows):
    observations = []
    with path.open("rb") as stream:
        lines = enumerate(stream, 1)
        for r in sorted(rows, key=lambda x: int(x["stdout_stats_line"])):
            pos_line = None
            stair_steps = overlap = n_actions = 0
            first_marker = first_action = None
            final_action = final_mode = None
            for i, line in lines:
                if i < int(r["stdout_start_line"]):
                    continue
                if i == int(r["stdout_stats_line"]):
                    if not line.startswith(b"episode_stats:"):
                        raise ValueError(f"stats locator failed at {path}:{i}")
                    break
                if PRESENCE.match(line):
                    pos_line = i
                    continue
                m = STEP.fullmatch(line.strip())
                if m:
                    t, mode, action = int(m[1]), m[2].decode(), int(m[3])
                    if t != n_actions:
                        raise ValueError(f"step discontinuity at {path}:{i}")
                    n_actions += 1
                    if mode == "get_close_to_stair":
                        stair_steps += 1
                        if pos_line is not None:
                            overlap += 1
                            if first_marker is None:
                                first_marker, first_action = pos_line, i
                    final_action, final_mode = action, mode
                    pos_line = None
            if n_actions != int(r["action_print_count"]) or final_action is None:
                raise ValueError(f"missing actions for {r['episode_uid']}")
            m = json.loads(r["metrics_json"])
            observations.append({
                "episode_uid": r["episode_uid"], "success": int(r["success"]),
                "endpoint_logger": r["failure_reason"], "stdout_path": str(path),
                "stats_line": r["stdout_stats_line"], "actions": n_actions, "final_action": final_action,
                "final_mode": final_mode, "stop_called": m["stop_called"],
                "terminal_env_distance_m": m["distance_to_goal"], "spl": m["spl"],
                "stair_approach_steps": stair_steps, "map_positive_stair_approach_steps": overlap,
                "first_overlap_marker_line": first_marker, "first_overlap_action_line": first_action,
            })
    return observations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not json.loads((args.index.parent / "audit.json").read_text())["audit_ok"]:
        raise ValueError("index audit is incomplete")
    with args.index.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    grouped = defaultdict(list)
    for row in rows:
        grouped[Path(row["stdout_path"])].append(row)
    observations = []
    for name, members in grouped.items():
        observations.extend(scan(name, members))
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "endpoint_observations.csv", observations)
    labels = []
    counters = defaultdict(Counter)
    for s in observations:
        group = counters["success" if s["success"] else "failure"]
        group["episodes"] += 1
        group["policy_selected_stop"] += s["final_action"] == 0
        group["logged_500_actions"] += s["actions"] == 500
        group["stair_approach_observed"] += s["stair_approach_steps"] > 0
        group["positive_map_and_stair_approach_printed_same_cycle"] += s["map_positive_stair_approach_steps"] > 0
        group["terminal_distance_lt_0.1_without_final_stop"] += s["terminal_env_distance_m"] < 0.1 and s["final_action"] != 0
        if not s["success"]:
            labels.append({
                "episode_uid": s["episode_uid"], "L1_logger": s["endpoint_logger"],
                "L1_final_action": s["final_action"], "L1_actions": s["actions"],
                "L1_env_distance_m": s["terminal_env_distance_m"], "L1_source": s["stdout_path"],
                "L1_stats_line": s["stats_line"], "L2_primary": "not_adjudicated",
                "L3_upstream": "not_adjudicated", "L4_design": "unknown", "L5_recovery": "untested",
            })
    write_rows(args.out / "episode_failure_labels.csv", labels)
    with (args.out / "screen_summary.json").open("x") as f:
        json.dump(counters, f, indent=2)
    print(json.dumps(counters))


if __name__ == "__main__":
    main()
