"""Join the fixed video pilot to verified baseline records and matched controls.

Read each selected stdout once. All per-action quantities describe policy choices.
"""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


STEP = re.compile(r"Step:\s*(\d+)\s*\|\s*Mode:\s*([\w-]+)\s*\|\s*Action:\s*(\d+)\b")
POLICY_EVENTS = (
    ("map_has_target", re.compile(r"have the target object\?\s+(True|False)")),
    ("goal_distance_xy", re.compile(r"cur_dis_to_goal:\s*([-+0-9.eE]+)")),
    ("goal_invalidated", re.compile(r"^\s*invalid navigation goal, explore\s*$")),
    ("verification_reject", re.compile(r"^\s*ignore the detection\s*$")),
    ("map_update_call", re.compile(r"^\s*update the object[ _]map\s*$")),
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def distance(row):
    try:
        value = float(row["initial_geodesic_distance"])
        if math.isfinite(value) and value >= 0:
            return value
    except (ValueError, TypeError, KeyError):
        pass
    return None


def pair_cases(index, pilot, seed):
    by_key = {}
    for row in index:
        key = (row["scene_id"], row["episode_id"])
        if key in by_key:
            raise ValueError(f"duplicate index identity {key}")
        by_key[key] = row
    selected, design = [], []
    used = set()
    for video in pilot:
        key = video["scene"], video["episode_id"]
        case = by_key[key]
        if case["identity_basis"] in ("", "unresolved"):
            raise ValueError(f"unresolved case identity {key}")
        if float(case["success"]) != 0 or case["failure_reason"] != video["failure_reason"]:
            raise ValueError(f"endpoint join mismatch {key}")
        if PurePosixPath(case["image_dir"]) != PurePosixPath(video["source"]):
            raise ValueError(f"frame source mismatch {key}")
        selected.append((case, video["sample_role"], case["episode_uid"]))
        candidates = [s for s in index if float(s["success"]) == 1 and s["scene_id"] == case["scene_id"]
                      and s["stdout_path"] == case["stdout_path"] and s["target_category"] == case["target_category"]
                      and (s["target_category"] or "").lower() not in ("", "unknown")
                      and s["identity_basis"] not in ("", "unresolved") and s["episode_uid"] not in used]
        case_d = distance(case)
        def rank(row):
            control_d = distance(row)
            difference = abs(case_d-control_d) if case_d is not None and control_d is not None else math.inf
            tie = hashlib.sha256(f"{seed}|{case['episode_uid']}|{row['episode_uid']}".encode()).digest()
            return difference, tie
        control = min(candidates, key=rank) if candidates else None
        entry = {"case_uid":case["episode_uid"],"case_role":video["sample_role"],
                 "candidate_controls":len(candidates),"control_uid":None,
                 "abs_start_distance_difference_m":None,"matching":"unmatched"}
        if control:
            used.add(control["episode_uid"])
            selected.append((control, "matched_success", case["episode_uid"]))
            diff = rank(control)[0]
            entry.update(control_uid=control["episode_uid"], matching="scene+target+attempt",
                         abs_start_distance_difference_m=diff if math.isfinite(diff) else None)
        design.append(entry)
    return selected, design


def summarize(row, role, case_uid, lines, output):
    steps, pending = [], []
    counts, actions = Counter(), Counter()
    first_navigate = final_distance = None
    start = int(row["stdout_start_line"])
    stats = int(row["stdout_stats_line"])
    metric_marker = False
    for n, line in lines:
        if n == stats:
            metric_marker = "episode_stats:" in line
        step = STEP.search(line)
        if step:
            t, mode, action = int(step[1]), step[2], int(step[3])
            if t != len(steps):
                raise ValueError(f"nonconsecutive policy sequence for {row['episode_uid']} at {n}: {t}")
            for ev in pending:
                ev["policy_step"] = t
                output.write(json.dumps(ev) + "\n")
                if ev["event"] == "goal_distance_xy":
                    final_distance = float(ev["value"])
            pending.clear()
            output.write(json.dumps({"episode_uid":row["episode_uid"],"event":"chosen_action",
                                     "policy_step":t,"stdout_line":n,"mode":mode,"value":action})+"\n")
            steps.append((t, mode, action))
            counts[mode] += 1
            actions[action] += 1
            if first_navigate is None and mode == "navigate":
                first_navigate = t
            continue
        for kind, regex in POLICY_EVENTS:
            hit = regex.search(line)
            if hit:
                pending.append({"episode_uid":row["episode_uid"],"event":kind,"stdout_line":n,
                                "value":hit[1] if hit.lastindex else None,
                                "policy_step":None})
    if not steps or not metric_marker or start > stats:
        raise ValueError(f"incomplete or misplaced episode slice {row['episode_uid']}")
    # No following Step marker means these lines have uncertain decision attribution.
    for ev in pending:
        output.write(json.dumps(ev)+"\n")
    return {"episode_uid":row["episode_uid"],"role":role,"matched_case_uid":case_uid,
            "scene":row["scene_id"],"target":row["target_category"],"identity_basis":row["identity_basis"],
            "failure_reason":row["failure_reason"],"success":int(float(row["success"])),
            "policy_steps":len(steps),"first_navigate":first_navigate,"last_policy_mode":steps[-1][1],
            "last_policy_action":steps[-1][2],"last_logged_goal_distance_xy_m":final_distance,
            "mode_counts":dict(counts),"action_counts":dict(actions),"metrics":json.loads(row["metrics_json"]),
            "stdout_path":row["stdout_path"],"stdout_start_line":start,"stdout_stats_line":stats}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("video_pilot", type=Path)
    p.add_argument("output", type=Path, help="new directory")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--remote-prefix", type=PurePosixPath)
    p.add_argument("--local-prefix", type=Path)
    a = p.parse_args()
    if bool(a.remote_prefix) != bool(a.local_prefix):
        p.error("supply both path prefixes together")
    selected, design = pair_cases(read_rows(a.index), read_rows(a.video_pilot), a.seed)
    a.output.mkdir(parents=True, exist_ok=False)
    grouped = defaultdict(list)
    for row, role, case_uid in selected:
        grouped[row["stdout_path"]].append((row,role,case_uid))
    summaries = []
    with (a.output / "events.jsonl").open("x", encoding="utf-8") as out:
        for path, records in sorted(grouped.items()):
            file = (a.local_prefix / PurePosixPath(path).relative_to(a.remote_prefix)
                    if a.remote_prefix else Path(path))
            ordered = iter(sorted(records, key=lambda r:int(r[0]["stdout_start_line"])))
            lines = []
            record = next(ordered)
            # Use the indexer's LF-delimited byte lines. A carriage return in a
            # progress bar must not introduce an extra line in the evidence locator.
            with file.open("rb") as stream:
                for n, raw in enumerate(stream, 1):
                    row, role, case_uid = record
                    if n >= int(row["stdout_start_line"]):
                        lines.append((n,raw.decode("utf-8", errors="replace")))
                    if n == int(row["stdout_stats_line"]):
                        summaries.append(summarize(row,role,case_uid,lines,out))
                        record = next(ordered, None)
                        if record is None:
                            break
                        lines = []
            if record is not None:
                raise ValueError(f"stdout truncated before {record[0]['episode_uid']}")
    for name, rows in [("matches.jsonl",design),("summaries.jsonl",summaries)]:
        with (a.output/name).open("x",encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
    meta = {"input_sha256":{str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in [a.index,a.video_pilot]},"seed":a.seed,"cases":len(design),
            "controls":len(summaries)-len(design)}
    (a.output/"provenance.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
