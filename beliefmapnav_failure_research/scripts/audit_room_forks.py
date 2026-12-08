"""Validate paired replay action tapes, decision states, and Habitat outcomes."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from build_episode_index import checksum, results
from room_fork_policy import CASES, read_tape


def logrows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def series(values):
    moves = list(values)
    return {"n":len(moves),"first":moves[:10],"last":moves[-1] if moves else None}


def arm(path, uid, gate, history):
    rows = logrows(path/"fork.jsonl")
    ev = lambda key: [r for r in rows if r["event"] == key]
    decisions=ev("action")
    if len(ev("header"))!=1 or ev("header")[0]["uid"]!=uid:
        raise ValueError("wrong episode header")
    if len(ev("end"))!=1 or [s["t"] for s in decisions]!=list(range(len(decisions))):
        raise ValueError("incomplete event log")
    sel=json.loads((path/"selected.json").read_text())
    if sel["uid"]!=uid: raise ValueError("Habitat dataset identity differs")
    prefix=decisions[:gate]
    suffix=decisions[gate:]
    if any(r["applied"]!=history[r["t"]][1] for r in prefix):
        raise ValueError("nonhistorical prefix action")
    if any(r["applied"]!=r["native"] for r in suffix):
        raise ValueError("non-native action after branch")
    camera=ev("camera_gate")
    candidates=ev("candidates")
    if len(camera)>1 or len(candidates)>1:
        raise ValueError("multiple gates")
    terminal=ev("end")[0]
    metrics=None
    if terminal["status"]=="natural_terminal":
        measured=results(path/"final_result.txt")
        if len(measured)!=1 or not terminal["activated"] or len(prefix)!=gate:
            raise ValueError("natural terminal lacking an evaluated intervention")
        metrics=measured[0]
    failed=series(s["t"] for s in prefix if s["applied"]!=s["native"])
    relative=sum(float(np.linalg.norm(np.subtract(b["robot_xy"],a["robot_xy"])))
                 for a,b in zip(suffix,suffix[1:]))
    moved=sum(np.linalg.norm(np.subtract(b["robot_xy"],a["robot_xy"]))>0.01
              for a,b in zip(suffix,suffix[1:]))
    summary={"termination":terminal,"matched_historical_prefix_actions":len(prefix),
             "divergent_original_action_proposals":failed,
             "prefix_mode_differences":series(s["t"] for s in prefix if s["mode"]!=s["historic_mode"]),
             "prefix_applied_actions_sha256":hashlib.sha256(bytes(s["applied"] for s in prefix)).hexdigest(),
             "dataset_sha256":sel["dataset_sha256"],"episode_sha256":sel["episode_sha256"],
             "config_sha256":sel["config_block_sha256"],"action_log_sha256":checksum(path/"fork.jsonl"),
             "camera_gate":camera[0] if camera else None,"candidates":candidates[0] if candidates else None,
             "release_events":ev("release"),"habitat_result":metrics,"suffix_decisions":len(suffix),
             "suffix_moving_transitions_before_last_action":int(moved),
             "suffix_m_before_last_action":relative,"suffix_modes":dict(Counter(s["mode"] for s in suffix))}
    return summary,decisions


def paired(a,b,g):
    x,y=a[:g+1],b[:g+1]
    n=min(len(x),len(y))
    return {"common_predecision_steps_compared":n,
            "rgb_differences":series(t for t in range(n) if x[t]["rgb_sha256"]!=y[t]["rgb_sha256"]),
            "depth_differences":series(t for t in range(n) if x[t]["depth_sha256"]!=y[t]["depth_sha256"]),
            "robot_xy_differences":series(t for t in range(n) if x[t]["robot_xy"]!=y[t]["robot_xy"]),
            "prefix_natural_action_differences":series(t for t in range(min(g,n)) if x[t]["native"]!=y[t]["native"]),
            "prefix_natural_goal_differences_over_10cm":series(t for t in range(min(g,n))
                    if np.linalg.norm(np.subtract(x[t]["aim"],y[t]["aim"]))>.10),
            "first_different_action_post_gate":next((t for t in range(g,min(len(a),len(b)))
                                                    if a[t]["applied"]!=b[t]["applied"]),None)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("batch",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--uid",choices=CASES,action="append")
    a=p.parse_args()
    with (a.root/"data/episode_master_index.csv").open() as f:
        rows={r["episode_uid"]:r for r in csv.DictReader(f)}
    report={}
    for uid in a.uid or CASES:
        gate=CASES[uid][0]
        tape=read_tape(a.root,uid)
        d={}
        actions={}
        for armname in ("original","bedroom"):
            matches=[]
            for path in sorted(a.batch.glob(f"policy_forks*/ep{uid.split(':')[1]}_{armname}/fork.jsonl")):
                observed=logrows(path)
                if observed and observed[-1].get("status")=="natural_terminal": matches.append(path.parent)
            if len(matches)!=1: raise ValueError(f"required one completed {uid} {armname}, found {matches}")
            work=matches[0]
            d[armname],actions[armname]=arm(work,uid,gate,tape)
            d[armname]["run_path"]=str(work)
            d[armname]["fixed_coordinate_fallback"]=any(
                    event["event"]=="historical_coordinate_intervention" for event in logrows(work/"fork.jsonl"))
        matches=paired(actions["original"],actions["bedroom"],gate)
        phase=d["original"]["candidates"],d["bedroom"]["candidates"]
        if all(phase):
            ca,cb=phase
            coords=lambda c: sorted(tuple(p) for p in c["route_xy"])
            matches.update(route_coordinates_equal=coords(ca)==coords(cb),
                           ordered_route_equal=ca["route_xy"]==cb["route_xy"],
                           original_predicted_frontier_equals_historical=[c["native_matches_historical"] for c in phase],
                           selected_aim_before_gate= [c["previous_goal"] for c in phase])
        report[uid]=dict(t=gate, historical_outcome=json.loads(rows[uid]["metrics_json"]),
                         arms=d, comparison=matches)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
