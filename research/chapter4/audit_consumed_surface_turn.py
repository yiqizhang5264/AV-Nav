"""Recompute supported orientation choices after a consumed, native-identical single turn."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def pinned_hook(launch):
    entry, = [Path(arg) for arg in launch["cmd"] if Path(arg).name == "source_pair.py"]
    source = entry.with_name("online_surface_pilot.py")
    git = ["git", "-C", str(source.parent)]
    commit = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    original = subprocess.check_output(git + ["show", f"{commit}:research/chapter4/{source.name}"])
    if commit != launch["commit"] or original != source.read_bytes():
        raise ValueError("Historical deployment hook differs from its recorded commit")
    spec = importlib.util.spec_from_file_location("pinned_surface_hook", source)
    hook = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = hook
    sys.dont_write_bytecode = True
    spec.loader.exec_module(hook)
    return hook, source


def arm_counts(rows, name):
    return dict(assessable=len(rows), nonzero=sum(r[name]["action"] is not None for r in rows),
                first_action_differs=sum(r[name]["different_from_native"] for r in rows))


def audit(record_file, out):
    folder = record_file.parent
    record = json.loads(record_file.read_text())
    launch_file = folder / "launch.json"
    launch = json.loads(launch_file.read_text())
    hook, source = pinned_hook(launch)
    trace_file = folder / "ch4_surface_memory.jsonl"
    prefix_file = folder / "prefix.jsonl"
    outcome_file = folder / "outcome.json"
    if record["prefix_sha"] != digest(prefix_file) or record["trace_sha"] != digest(trace_file):
        raise ValueError("Registered trace fingerprint differs")
    outcome = json.loads(outcome_file.read_text())
    prefix = read_lines(prefix_file)
    if record["arm"] != "memory_pilot_latest" or record["status"] != "complete" or outcome["truncated_protocol"]:
        raise ValueError("A completed natural latest-surface arm is required")
    if [q["action"] for q in prefix] != outcome["actions"] or len(prefix) != record["action_count"]:
        raise ValueError("Missing or mismatched returned actions")
    trace = read_lines(trace_file)
    install, = [q for q in trace if q["event"] == "install"]
    decisions = [q for q in trace if q["event"] == "decision"]
    if [q["t"] for q in decisions] != sorted(set(q["t"] for q in decisions)):
        raise ValueError("Ordinary frontier decision indices are not unique and ordered")
    if any(q["executed"] != prefix[q["t"]]["action"] for q in decisions):
        raise ValueError("Logged executed frontier action differs from Habitat")
    fired, = [q for q in decisions if q["triggered"]]
    t0 = fired["t"]
    if (abs(fired["latest"]) != 1 or fired["proposed"] != fired["native"] or
            any(q["native"] != q["executed"] for q in decisions)):
        raise ValueError("A single native-identical proposal and an unmodified trajectory are required")
    surfaces = {q["t"]: q for q in trace if q["event"] == "surface" and q["measured"]}
    rows = []
    after = [q for q in decisions if q["t"] > t0]
    observed_box_steps = [q["t"] for q in after if q["reason"] == "current_target_box"]
    for q in decisions:
        t = q["t"]
        if t < t0 or q["reason"] not in ("lost_target_reorient", "opportunity_consumed") or not q["history"]:
            continue
        observed = [surfaces[s] for s in q["history"]]
        if any(t - v["t"] > hook.WINDOW or t <= v["t"] or v["floor"] != q["floor"] for v in observed):
            raise ValueError("Stored surface is outside the eligible window or floor")
        cues = [v["cue"] for v in observed]
        xy = np.asarray(q["xy"])
        limit = min(hook.MAX_TURNS, install["budget"] - 1 - t)
        latest, spatial = hook.choose(cues, xy, q["yaw"], limit)
        dx, dy = np.asarray(cues[-1]["xyz"][:2]) - xy
        bearing = hook.wrap(math.degrees(math.atan2(dy, dx)) - q["yaw"])
        entry = dict(t=t, floor=q["floor"], source_times=q["history"], xy=q["xy"], yaw_deg=q["yaw"],
                     latest_bearing_deg=bearing, native_action=q["native"], executed_action=q["executed"])
        for name, n in (("latest", latest), ("spatial", spatial)):
            action = 2 if n > 0 else 3 if n < 0 else None
            entry[name] = dict(signed_turns=n, action=action, different_from_native=action is not None and action != q["native"])
        if t == t0 and (latest != fired["latest"] or spatial != fired["spatial"] or entry["latest"]["action"] != fired["proposed"]):
            raise ValueError("Recomputed choice disagrees with the only live trigger")
        rows.append(entry)
    later = [r for r in rows if r["t"] > t0]
    first = next((r for r in later if r["latest"]["different_from_native"]), None)
    # An unmeasured new box or a missing frontier log could have supplied a different cue.
    proven = None
    if first:
        eligible = {r["t"] for r in later}
        if all(t in eligible for t in range(t0 + 1, first["t"] + 1)):
            proven = first["t"]
    report = dict(
        uid=record["uid"], episode_row_sha256=record["row_sha256"], executed_arm=record["arm"],
        deployment_commit=launch["commit"], success=record["success"], spl=record["spl"], actions=len(prefix),
        input_sha256={str(p): digest(p) for p in (record_file, launch_file, source, trace_file, prefix_file, outcome_file)},
        audit_code_sha256=digest(Path(__file__)), trigger=t0, measured_surface_records=list(surfaces.values()),
        actual_changed_frontier_actions=sum(q["native"] != q["executed"] for q in decisions),
        ordinary_frontier_decisions=len(decisions), ordinary_after_trigger=len(after),
        after_trigger_reasons=dict(Counter(q["reason"] for q in after)),
        after_trigger_visible_box_without_new_surface=observed_box_steps,
        after_consumption_with_no_saved_surface=sum(q["reason"] == "opportunity_consumed" and not q["history"] for q in after),
        from_trigger={k: arm_counts(rows, k) for k in ("latest", "spatial")},
        after_trigger={k: arm_counts(later, k) for k in ("latest", "spatial")},
        first_distinct_latest_with_stored_history=first["t"] if first else None,
        first_distinct_latest_with_no_intervening_unlogged_frame=proven,
        action_codes={"1": "forward", "2": "left", "3": "right"},
        scope="Post-hoc feasibility on the recorded natural path. Uses only surfaces saved before the native-identical "
              "turn consumed the opportunity. After consumption the deployed hook skips new SAM/depth measurements; "
              "ordinary-step current-box flags alone cannot establish usable new surfaces, and other branches may lack "
              "a decision log. Alternative steps on one trajectory are correlated opportunities. Executing the first "
              "different action may change all later observations. No counterfactual navigation outcome is measured.",
        rows=rows)
    out.mkdir(parents=True, exist_ok=False)
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.record, args.out)
