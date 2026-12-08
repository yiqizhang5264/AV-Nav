"""Audit an isolated live control/treatment pair against its archived episode."""
import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path

from build_episode_index import checksum, results


UNKNOWN = object()
STEP = re.compile(r"Step:\s*(\d+)\s*\|\s*Mode:\s*([^|]+?)\s*\|\s*Action:\s*(\d+)\b")
INPUTS = ("mode_before", "robot_xy", "lookup_goal_xy", "rgb_sha256")
OUTPUTS = ("mode", "action", "goal_xy")
GATE_INPUTS = ("line", "original_near", "hard_attempt", "first", "qualifies", "progress_m",
               "max_aim_drift_m", "current_drift_m", "reference_xy", "near_count_at_check", "attempts_at_check")


def jsonlines(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def matching(records, key, value):
    found = [r for r in records if r.get(key) == value]
    if len(found) != 1:
        raise ValueError(f"Expected one record for {key}={value!r}; got {len(found)}")
    return found[0]


def check(table, name, t, a, b):
    record = table.setdefault(name, dict(compared=0, unknown=0, mismatches=0, first_mismatch=None))
    if a is UNKNOWN or b is UNKNOWN:
        record["unknown"] += 1
        return
    if isinstance(a, list) and isinstance(b, list):
        equal = len(a) == len(b) and all(abs(i-j) <= 1e-4 for i,j in zip(a,b))
    elif isinstance(a, float) and isinstance(b, (int, float)):
        equal = abs(a-b) <= 1e-4
    else:
        equal = a == b
    record["compared"] += 1
    if not equal:
        record["mismatches"] += 1
        if record["first_mismatch"] is None:
            record["first_mismatch"] = dict(t=t, reference=a, actual=b)


def value(row, field):
    item = row.get(field, UNKNOWN)
    if item is None and field in ("rgb_sha256", "robot_xy", "mode", "action"):
        return UNKNOWN
    return item


def file_in(arm, name):
    direct = arm/name
    if direct.is_file():
        return direct
    paths = list(arm.rglob(name))
    if len(paths) > 1:
        raise ValueError(f"Ambiguous {name} in {arm}: {paths}")
    return paths[0] if paths else None


def load_arm(run, name, uid):
    candidates = [p for p in (run/name,run/"arms"/name) if p.is_dir()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one {name} arm in {run}")
    arm = candidates[0]
    events, end_file = file_in(arm, "events.jsonl"), file_in(arm, "end.json")
    if not events or not end_file:
        raise ValueError(f"Incomplete {name} arm: events={events}, end={end_file}")
    rows = list(jsonlines(events))
    end = json.loads(end_file.read_text(encoding="utf-8-sig"))
    if any(row.get("t") != t or row.get("uid",uid) != uid for t,row in enumerate(rows)):
        raise ValueError(f"Unexpected decision order or identity in {events}")
    if end.get("uid",uid) != uid or end["steps"] != len(rows):
        raise ValueError(f"End marker disagrees with decisions in {name}")
    if rows and (rows[-1]["mode"],rows[-1]["action"]) != (end["last_mode"],end["last_action"]):
        raise ValueError(f"Last action/mode mismatch for {name}")
    selected = file_in(arm,"selected.json")
    launch = file_in(arm,"pilot_launch.json")
    for marker in (selected, launch):
        if marker and json.loads(marker.read_text(encoding="utf-8-sig"))["uid"] != uid:
            raise ValueError(f"Selected episode mismatch in {name}")
    paths = [events,end_file]
    log = file_in(arm, "worker.log") or file_in(arm, "stdout.log")
    crosscheck = {}
    if log:
        actions = {}
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = STEP.search(line)
                if match:
                    t, mode, action = match.groups()
                    if int(t) in actions:
                        raise ValueError(f"Duplicate stdout decision {name}:{t}")
                    actions[int(t)] = [mode.strip(),int(action)]
        for row in rows:
            t = row["t"]
            for i, field in enumerate(("mode","action")):
                check(crosscheck,field,t,actions[t][i] if t in actions else UNKNOWN,row[field])
        paths.append(log)
    qualifying = [r["t"] for r in rows if (r.get("cap_check") or {}).get("qualifies")
                  and (r.get("cap_check") or {}).get("first")]
    releases = [r["t"] for r in rows if (r.get("cap_check") or {}).get("release")]
    if (end.get("first_qualifying_t") != next(iter(qualifying),None) or end.get("release_steps",[]) != releases
            or end.get("arm",name) != name or (name == "control" and releases)):
        raise ValueError(f"Inconsistent qualification or control intervention in {name}")
    result = file_in(arm,"final_result.txt")
    records = results(result) if result and result.stat().st_size else []
    if result:
        paths.append(result)
    if selected:
        paths.append(selected)
    if launch:
        paths.append(launch)
    qwen_file = file_in(arm,"recent_approach_qwen.jsonl")
    qwen = list(jsonlines(qwen_file)) if qwen_file else None
    if qwen_file:
        paths.append(qwen_file)
    terminal = end["status"] == "natural_terminal"
    if len(records) > 1:
        raise ValueError(f"Multiple terminal measurements for {name}")
    metrics = records[0]["metrics"] if terminal and records else None
    return rows, dict(end=end, uid_evidence="selected.json" if selected else "pilot_launch.json" if launch else
                      ("events/end" if end.get("uid") == uid or any(r.get("uid")==uid for r in rows) else None),
                      first_qualifying_t=next(iter(qualifying),None), release_steps=releases,
                      cached_qwen_calls=qwen,
                      stdout_crosscheck=crosscheck, terminal_metrics=metrics,
                      terminal_result_status=("recorded" if metrics is not None else
                      ("missing_after_natural_end" if terminal else "not_an_episode_endpoint")),
                      file_sha256={str(p.relative_to(arm)):checksum(p) for p in paths})


def passive_rows(study, uid):
    manifest = study/"aggregates/matched_handoff_passive_points_01"/("ep"+uid.rsplit(":",1)[1]+".json")
    if not manifest.is_file():
        return {}, None
    info = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if info.get("uid") != uid:
        return {}, None
    path = Path(info["record_directory"])/"observer.jsonl"
    if not path.is_file():
        return {}, None
    reader = jsonlines(path)
    if next(reader)["uid"] != uid:
        raise ValueError(f"Passive reference ID mismatch: {path}")
    output = {}
    for r in reader:
        if "t" not in r:
            continue
        lookups = [e["goal"] for e in r["events"] if e["kind"] == "lookup"]
        rgb = next((v["rgb_sha256"] for v in r["views"] if v["camera"] == 0 and v.get("rgb_sha256")), UNKNOWN)
        output[r["t"]] = dict(robot_xy=r["xy"], goal_xy=r["goal_after"] if r["mode"]=="navigate" else None,
                              mode_before=r["mode_before"], lookup_goal_xy=lookups[0] if len(lookups)==1 else UNKNOWN,
                              rgb_sha256=rgb, mode=r["mode"], action=r["action"])
    return output, str(path)


def compare_history(rows, history, passive, stop):
    original, replay = {}, {}
    for r in rows:
        t = r["t"]
        if t > stop:
            break
        h = history[t] if t < len(history) else {}
        p = passive.get(t,{})
        # At the anchor, current observation/pose are still pre-intervention; action and mode are downstream.
        for field in INPUTS + (OUTPUTS if t < stop else ()):
            check(replay, field,t,value(p,field),value(r,field))
        if t < stop:
            for f in ("mode","action"):
                check(original,f,t,value(h,f),value(r,f))
            if h.get("mode") == "navigate":
                rho = [e["value"] for e in h["events"] if e["event"]=="goal_xy_m"]
                actual = math.dist(r["robot_xy"],r["goal_xy"]) if r.get("goal_xy") is not None and r.get("robot_xy") is not None else UNKNOWN
                check(original,"navigate_goal_range_m",t,rho[0] if len(rho)==1 else UNKNOWN,actual)
    return dict(original_stdout=original, independent_passive_run=replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("uid")
    a = parser.parse_args()
    with (a.study/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        base = matching(csv.DictReader(f),"episode_uid",a.uid)
    hist = matching(jsonlines(a.study/"diagnostics/module_events_02/timeline.jsonl.gz"),"episode_uid",a.uid)
    history = hist["rows"]
    if hist["stdout_path"] != base["stdout_path"] or any(r["policy_step"] != t for t,r in enumerate(history)):
        raise ValueError("Historical log identity or ordering mismatch")
    c,ca = load_arm(a.run,"control",a.uid)
    b,ba = load_arm(a.run,"treatment",a.uid)
    eligible = [v for v in (ca["first_qualifying_t"],ba["first_qualifying_t"]) if v is not None]
    anchor = min(eligible) if eligible else None
    common = min(len(b),len(c))
    limit = anchor if anchor is not None else common
    prefix, decision, gate = {}, {}, {}
    for t in range(min(limit,common)):
        for f in INPUTS+OUTPUTS+("last_goal_xy","near_count","attempts"):
            check(prefix,f,t,value(c[t],f),value(b[t],f))
    if anchor is not None and anchor < common:
        for f in INPUTS:
            check(decision,f,anchor,value(c[anchor],f),value(b[anchor],f))
        for f in GATE_INPUTS:
            check(gate,f,anchor,value(c[anchor].get("cap_check") or {},f),value(b[anchor].get("cap_check") or {},f))
    passive, path = passive_rows(a.study,a.uid)
    historical = compare_history(b, history, passive, limit)
    control_history = compare_history(c,history,passive,limit)
    bm = json.loads(base["metrics_json"])
    summary = dict(uid=a.uid,control=ca,treatment=ba,original=dict(steps=len(history),metrics=bm,
                   stdout=hist["stdout_path"]),first_eligible_anchor=anchor,common_finished_steps=common,
                   compared_pre_decisions=min(limit,common),paired_prefix=prefix,
                   paired_anchor_inputs=decision,paired_anchor_gate_inputs=gate,
                   equal_qualifying_steps=ca["first_qualifying_t"]==ba["first_qualifying_t"],
                   original_vs_treatment_prefix=historical,original_vs_control_prefix=control_history,
                   passive_reference=path,historical_raw_rgb_and_selected_xy="original timeline contains neither; passive observer is a separate run",
                   xy_component_tolerance_m=1e-4,
                   prefix_cap_scope="A capped arm has no terminal SR or SPL. A natural result compares to the historical endpoint.")
    summary["anchor_decisions"] = (dict(control=c[anchor],treatment=b[anchor])
                                   if anchor is not None and anchor < common else None)
    summary["new_arm_observed_prefix_diverged"] = any(
        v["mismatches"] for table in (prefix,decision,gate) for v in table.values())
    if ba["terminal_metrics"] is not None:
        summary["natural_treatment_minus_historical"]={k:ba["terminal_metrics"][k]-bm[k] for k in ("success","spl")}
    with (a.run/"pair_summary.json").open("x",encoding="utf-8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
