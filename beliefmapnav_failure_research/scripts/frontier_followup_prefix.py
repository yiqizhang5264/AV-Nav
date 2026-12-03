"""Summarize the two recorded frontier decision prefixes in wave 1, without running a policy."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re


STEP = re.compile(r"Step: (\d+) \| Mode: ([\w-]+) \| Action: (\d+)")
BRANCHES = {
    "local_stop_override": "Might stop, change to move forward.",
    "stair_disabled_message": "is disabled due to no movement.",
    "cyclic_suppression": "Suppressed cyclic frontier.",
    "all_cyclic": "All frontiers are cyclic.",
    "no_frontiers": "No frontiers found during exploration, stopping.",
}
PINNED = {
    "vlfm/policy/itm_policy.py": "4f12ea61bd85ddc61bbf083a7a930c7d3f911f6177667a2074e1489cc52ac605",
    "vlfm/policy/base_objectnav_policy.py": "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d",
    "vlfm/planner/SA_inte.py": "de3c95763d47e489337032b8de31333ac09a733dfab9c4b00647aa7ce48f53a9",
    "vlfm/policy/utils/acyclic_enforcer.py": "905c4cd56bec9d021f2be688018d1e0c2bda6cb1e87aff97a634f729fe305278",
    "vlfm/utils/geometry_utils.py": "3e7e65ed108bcb58b42aa88c17caeb8e5723f27c1443617e568cd706a38c13ea",
    "vlfm/mapping/map_utils.py": "57da0dcb36db00e0a8915de4e0bac4445212f9369865d5d5a1a91cf72b0f3ed1",
    "vlfm/mapping/map_utils_semantic.py": "0086a483c3a5b3c00780d2c9759f3996050213f67437d3066466f3c038064536",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_log(path, end):
    modes = Counter()
    transitions = []
    full = Counter()
    prefix = Counter()
    next_step = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            for name, flag in BRANCHES.items():
                if flag in line:
                    full[name] += 1
                    if next_step <= end:
                        prefix[name] += 1
            match = STEP.fullmatch(line.strip())
            if match:
                t = int(match[1])
                if t != next_step:
                    raise ValueError(f"Unexpected step {t} in {path} after {next_step - 1}")
                if t <= end:
                    modes[match[2]] += 1
                    if not transitions or transitions[-1]["mode"] != match[2]:
                        transitions.append({"t": t, "mode": match[2]})
                next_step += 1
    if next_step <= end:
        raise ValueError(f"Incomplete log {path}")
    return {
        "decisions": next_step, "inclusive_prefix_modes": modes, "mode_starts": transitions,
        "inclusive_prefix_messages": {name: prefix[name] for name in BRANCHES},
        "whole_run_messages": {name: full[name] for name in BRANCHES},
    }


def inspect_observer(path, end, inspect_from):
    selected = []
    previous = None
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        for expected, line in enumerate(stream):
            row = json.loads(line)
            if row["t"] != expected:
                raise ValueError(f"Nonsequential step in {path}")
            if row["t"] > end:
                break
            events = row["events"]
            goals = [e for e in events if e["kind"] == "pointnav"]
            lookups = [e["goal"] for e in events if e["kind"] == "lookup"]
            if len(goals) > 1 or len(lookups) > 1:
                raise ValueError(f"Ambiguous goals in {path}, step {expected}")
            if goals:
                goal = goals[0]["goal"]
                if expected >= inspect_from:
                    selected.append({
                        "t": expected, "floor": row["floor"], "xy": row["xy"],
                        "pointnav_goal": goal, "object_lookup": lookups,
                        "mode": row["mode"], "allow_stop": goals[0]["allow_stop"],
                        "action": row["action"],
                        "delta_previous_pointnav_m": None if previous is None else math.dist(previous, goal),
                    })
                previous = goal
    return {"uid": header["uid"], "local_goals": selected}


def summarize(root):
    source = {name: sha(root / "runtime" / name) for name in PINNED}
    if source != PINNED:
        raise ValueError("Active source differs from the audited decision logic")
    episodes = {}
    for episode, end, start in ((83, 33, 29), (56, 13, 12)):
        dirs = {arm: root / "paired_02" / f"ep{episode}_{arm}" for arm in ("A0", "A1", "L")}
        arms = {arm: audit_log(directory / "stdout.log", end) for arm, directory in dirs.items()}
        equal = {}
        for t in range(start, end + 1):
            digests = {arm: sha(d / "merge_images" / "1" / f"{t}.jpg") for arm, d in dirs.items()}
            equal[t] = [arm for arm in ("A0", "A1") if digests[arm] == digests["L"]]
        episodes[episode] = {
            "prefix_inclusive_end": end, "arms": arms, "arms_with_same_full_jpg_as_L": equal,
            "observer": inspect_observer(dirs["L"] / "observer.jsonl", end, start),
        }
    return {"schema": 1, "source_sha256": source, "episodes": episodes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.experiment), indent=2))
