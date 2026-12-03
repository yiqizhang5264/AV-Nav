"""Find a conservative lower bound on consecutive legal STOP decisions before termination."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from screen_endpoints import STEP


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def examine(row, window, steps, threshold):
    uid = row["episode_uid"]
    n = int(row["action_print_count"])
    if (not steps or len(steps) != n or int(row["last_policy_step"]) != n - 1
            or int(window["policy_step"]) != n - 1 or int(row["success"]) != 0):
        raise ValueError(f"Episode boundary or identity mismatch for {uid}")
    if any(step != t for t, (step, _, _, _) in enumerate(steps)):
        raise ValueError(f"Step sequence has gaps at {uid}")
    if any(action not in (1, 2, 3, 4, 5) for _, _, action, _ in steps):
        raise ValueError(f"STOP/unknown action in selected trace {uid}")
    last_t, mode, last_action, last_line = steps[-1]
    stats = json.loads(row["metrics_json"])
    post, delta = stats["distance_to_goal"], stats["distance_to_goal_reward"]
    pre = post + delta
    if (not math.isfinite(pre) or not 0 <= pre < threshold
            or pre != float(window["pre_action_distance_m"]) or post != float(window["post_action_distance_m"])
            or delta != float(window["distance_to_goal_reward"])
            or mode != window["final_mode"] or last_action != int(window["action"])):
        raise ValueError(f"Window disagrees with indexed endpoint at {uid}")
    # At decision i the agent has already executed actions 0..i-1. The last
    # action itself can move forward: its PRE-action distance is still known.
    # LOOK operates on sensors alone. Habitat-Sim applies a position filter
    # to body turns as well as to forward motion, so a turn is a boundary
    # for what we can establish from this action log alone.
    start = last_t
    while start > 0 and steps[start - 1][2] in (4, 5):
        start -= 1
    candidate_start = start
    while candidate_start > 0 and steps[candidate_start - 1][2] in (2, 3, 4, 5):
        candidate_start -= 1
    previous = steps[start - 1] if start else None
    return dict(episode_uid=uid, target=row["target_category"], stdout_path=row["stdout_path"],
                stats_line=int(row["stdout_stats_line"]), pre_final_distance_m=pre, post_final_distance_m=post,
                distance_to_goal_reward=delta, last_action=last_action, last_mode=mode,
                first_proven_policy_step=start, final_policy_step=last_t,
                consecutive_legal_stop_decisions_lower_bound=last_t-start+1,
                first_action_line=steps[start][3], final_action_line=last_line,
                blocking_previous_possible_move_step=previous[0] if previous else "",
                blocking_previous_possible_move_action=previous[2] if previous else "",
                blocking_previous_possible_move_line=previous[3] if previous else "",
                annotated_action_rows=json.dumps(steps[start:], separators=(",", ":")),
                candidate_first_policy_step=candidate_start, candidate_first_action_line=steps[candidate_start][3],
                candidate_consecutive_decisions_if_turn_distance_unchanged=last_t-candidate_start+1,
                candidate_action_rows=json.dumps(steps[candidate_start:], separators=(",", ":")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("windows", type=Path, help="audit_final_opportunity.py windows.csv")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    summary_path = args.windows.with_name("summary.json")
    input_summary = json.loads(summary_path.read_text())
    threshold = input_summary["threshold_m"]
    windows = read(args.windows)
    if len(windows) != input_summary["missed_final_opportunity"] or len({w["episode_uid"] for w in windows}) != len(windows):
        raise ValueError("Window census mismatch")
    rows = read(args.index)
    by_uid = {r["episode_uid"]: r for r in rows}
    if len(by_uid) != len(rows):
        raise ValueError("Duplicate index identity")
    files = defaultdict(list)
    for w in windows:
        row = by_uid[w["episode_uid"]]
        if (row["stdout_path"] != w["stdout_path"] or row["stdout_stats_line"] != w["stats_line"]
                or row["final_result_path"] != w["final_result"] or row["result_start_line"] != w["first_result_line"]):
            raise ValueError(f"Evidence locator mismatch for {row['episode_uid']}")
        files[Path(row["stdout_path"])].append((row, w))
    out = []
    for path, members in files.items():
        with path.open("rb") as stream:
            lines = enumerate(stream, 1)
            for row, w in sorted(members, key=lambda pair:int(pair[0]["stdout_stats_line"])):
                steps = []
                for i, line in lines:
                    if i < int(row["stdout_first_step_line"]):
                        continue
                    if i == int(row["stdout_stats_line"]):
                        if not line.startswith(b"episode_stats:"):
                            raise ValueError(f"Wrong stats locator at {path}:{i}")
                        break
                    if line.startswith(b"Step:"):
                        m = STEP.fullmatch(line.strip())
                        if not m:
                            raise ValueError(f"Malformed action at {path}:{i}")
                        steps.append((int(m[1]), m[2].decode(), int(m[3]), i))
                else:
                    raise ValueError(f"No endpoint at {path}:{row['stdout_stats_line']}")
                out.append(examine(row, w, steps, threshold))
    out.sort(key=lambda r:r["episode_uid"])
    bounds = [r["consecutive_legal_stop_decisions_lower_bound"] for r in out]
    candidates = [r["candidate_consecutive_decisions_if_turn_distance_unchanged"] for r in out]
    report = dict(schema_version=2, windows=len(out), threshold_m=threshold, lower_bound_counts=dict(Counter(bounds)),
                  at_least_two=sum(v >= 2 for v in bounds), at_least_three=sum(v >= 3 for v in bounds),
                  maximum_lower_bound=max(bounds, default=None),
                  candidate_length_counts=dict(Counter(candidates)),
                  candidate_at_least_two=sum(v >= 2 for v in candidates),
                  candidate_at_least_three=sum(v >= 3 for v in candidates),
                  maximum_candidate_length=max(candidates, default=None),
                  direct_evidence="Logged actions, modes, LF locations, terminal geodesic distance and final distance delta.",
                  inference="Last d_pre = d_post + distance_to_goal_reward. Only camera actions 4 and 5 extend the strict bound. Body actions 1, 2 and 3 pass a navigation position filter.",
                  candidate_definition="Candidate windows also cross body turns 2 and 3, conditional on unchanged geodesic distance. These lengths reproduce the schema-1 values; earlier individual distances require validation.",
                  annotated_action_rows_schema=["policy_step", "logged_mode", "logged_action", "stdout_lf_line"],
                  input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (args.index, args.windows, summary_path)})
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"tail.csv").open("x", encoding="utf-8", newline="") as f:
        if out:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
        else:
            csv.writer(f).writerow(["episode_uid", "consecutive_legal_stop_decisions_lower_bound"])
    with (args.out/"summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
