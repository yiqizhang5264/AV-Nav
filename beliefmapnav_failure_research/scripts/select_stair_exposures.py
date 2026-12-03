"""Locate the first positive-map print followed by a stair approach in every screened-positive episode."""
import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import re

import probe_action_geometry as geometry
from screen_endpoints import PRESENCE, STEP


NEGATIVE = re.compile(rb"^have the target object\?\s+False\s*$")


def validate_window(row, screen, lines):
    n = count = stair_count = 0
    last_true = last_answer = first = last_action = last_mode = None
    false_prints = 0
    stop_line = int(row["stdout_stats_line"])
    reached_endpoint = False
    for line, raw in lines:
        if line == stop_line:
            reached_endpoint = raw.startswith(b"episode_stats:")
            break
        if PRESENCE.match(raw):
            last_true = line
            last_answer = "True"
        elif NEGATIVE.match(raw):
            false_prints += 1
            last_answer = "False"
        elif raw.startswith(b"Step:"):
            match = STEP.fullmatch(raw.strip())
            if not match or int(match[1]) != n or not 0 <= int(match[3]) <= 5:
                raise ValueError(f"Invalid Step in {row['stdout_path']}:{line}")
            last_mode, last_action = match[2].decode(), int(match[3])
            if last_mode == "get_close_to_stair":
                stair_count += 1
                if last_true is not None:
                    count += 1
                    if first is None:
                        first = (n, last_action, last_true, line, false_prints, last_answer)
            n += 1
            last_true = last_answer = None
            false_prints = 0
    if (not reached_endpoint or first is None or count != int(screen["map_positive_stair_approach_steps"])
            or stair_count != int(screen["stair_approach_steps"]) or n != int(row["action_print_count"])
            or n != int(screen["actions"]) or last_action != int(screen["final_action"])
            or last_mode != screen["final_mode"] or first[2] != int(screen["first_overlap_marker_line"])
            or first[3] != int(screen["first_overlap_action_line"])):
        raise ValueError(f"Screen, log and master disagree at {row['episode_uid']}")
    metrics = json.loads(row["metrics_json"])
    post = float(metrics["distance_to_goal"])
    pre = post + float(metrics["distance_to_goal_reward"])
    if not math.isfinite(post) or not math.isfinite(pre):
        raise ValueError("Invalid historical endpoint distance")
    t, center_action, marker, action_line, false_count, last_answer = first
    return dict(episode_uid=row["episode_uid"], scene_id=row["scene_id"], target_category=row["target_category"],
                success=int(row["success"]), first_overlap_marker_line=marker, first_overlap_action_line=action_line,
                center_step=t, center_action=center_action, first_cycle_false_map_print_count=false_count,
                first_cycle_last_printed_map_answer=last_answer,
                map_positive_stair_approach_steps=count, stair_approach_steps=stair_count,
                policy_actions=n, final_action=last_action, last_pre_env_distance_m=pre,
                terminal_env_distance_m=post, stdout_path=row["stdout_path"],
                stdout_start_line=row["stdout_start_line"], stdout_stats_line=row["stdout_stats_line"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "observations", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    rows, screens = geometry.read_csv(a.index), geometry.read_csv(a.observations)
    index = {r["episode_uid"]: r for r in rows}
    if len(rows) != len(index) or len(screens) != len(rows) or {s["episode_uid"] for s in screens} != index.keys():
        raise ValueError("Screen and index must cover the same unique episodes")
    grouped = defaultdict(list)
    for s in screens:
        row = index[s["episode_uid"]]
        count = int(s["map_positive_stair_approach_steps"])
        if (count < 0 or s["stdout_path"] != row["stdout_path"] or s["stats_line"] != row["stdout_stats_line"]
                or s["success"] != row["success"]):
            raise ValueError(f"Invalid indexed exposure identity at {s['episode_uid']}")
        if count > 0:
            grouped[Path(row["stdout_path"])].append((row, s))
    records = []
    for path, members in grouped.items():
        with path.open("rb") as f:
            lines = enumerate(f, 1)
            next_line = 1
            for row, s in sorted(members, key=lambda pair: int(pair[0]["stdout_start_line"])):
                begin, end = int(row["stdout_start_line"]), int(row["stdout_stats_line"])
                if not next_line <= begin <= end:
                    raise ValueError("Overlapping selected stdout slices")
                section = itertools.islice(lines, begin-next_line, end-next_line+1)
                records.append(validate_window(row, s, section))
                next_line = end+1
    records.sort(key=lambda r: r["episode_uid"])
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "pilot.csv").open("x", encoding="utf-8", newline="") as f:
        fields = list(records[0]) if records else ["episode_uid", "center_step"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    summary = dict(total_indexed=len(index), selected=len(records), success_counts=Counter(r["success"] for r in records),
                   mixed_first_cycles=sum(r["first_cycle_false_map_print_count"] > 0 for r in records),
                   exposure="All indexed episodes with one or more cycles containing a positive map print followed by "
                            "a get_close_to_stair Step before any other printed action. Center is the first such action.",
                   input_sha256={str(p): geometry.checksum(p) for p in (a.index, a.observations, Path(__file__))},
                   selection_sha256=geometry.checksum(a.out / "pilot.csv"))
    (a.out / "selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
