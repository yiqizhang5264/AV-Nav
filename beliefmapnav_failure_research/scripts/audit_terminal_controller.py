"""Audit observable terminal branches, planar goal control and protocol distance in the original cohort."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

from build_episode_index import checksum


def unique_scalar(row, key):
    hits = [e for e in row["events"] if e["event"] == key]
    if len(hits) > 1:
        raise ValueError(f"Ambiguous {key} at action line {row['action_line']}")
    if hits and not math.isfinite(hits[0]["value"]):
        raise ValueError(f"Nonfinite {key}")
    return hits[0] if hits else {}


def terminal_branch(row, xy):
    if row["action"] != 0:
        return "no_STOP"
    events = {e["event"] for e in row["events"]}
    if "frontier_stop_current_floor" in events:
        return "frontier_current_floor_empty"
    if "frontier_stop_all_floors" in events:
        return "frontier_all_floors_empty"
    if row["mode"] != "navigate" or xy is None:
        return "other_or_unresolved_STOP"
    if xy <= 0.6:
        return "navigate_xy_at_most_0.6"
    if xy < 1.0:
        return "navigate_xy_change_below_0.1"
    return "navigate_pointnav_delegated"


def category(distance, radius):
    if distance < radius:
        return "inside_protocol"
    if distance < 1:
        return "outside_protocol_below_1m"
    return "at_least_1m"


def review(uid, master, native, timeline):
    rows = timeline["rows"]
    trace = native["cached_distance_trace_m"]
    radius = native["radius_m"]
    if (native["status"] != "aligned" or len(rows) != len(trace)-1 or rows[-1]["action"] != native["final_action"]
            or master["stdout_path"] != timeline["stdout_path"]):
        raise ValueError(f"Unverified or mismatched episode {uid}")
    incident = []
    n_nav = missing_xy = missing_theta = 0
    for t,row in enumerate(rows):
        if row["policy_step"] != t or row["distance_m"] != trace[t]:
            raise ValueError(f"Timeline and full measurement disagree at {uid} {t}")
        if row["mode"] != "navigate":
            continue
        n_nav += 1
        xy = unique_scalar(row,"goal_xy_m")
        bearing = unique_scalar(row,"origin_theta_rad")
        missing_xy += int(not xy)
        missing_theta += int(not bearing)
        if not xy or not 0.6 < xy["value"] < 1 or row["action"] != 1:
            continue
        theta = None if not bearing else math.atan2(math.sin(bearing["value"]),math.cos(bearing["value"]))
        incident.append(dict(uid=uid,step=t,action_line=row["action_line"],xy_line=xy["lf"],bearing_line=bearing.get("lf"),
            policy_xy_m=xy["value"],bearing_rad=theta,behind=None if theta is None else abs(theta)>math.pi/2,
            pre_viewpoint_m=trace[t],post_viewpoint_m=trace[t+1],
            moved_out_of_protocol=trace[t]<radius<=trace[t+1],entered_protocol=trace[t]>=radius>trace[t+1]))
    last = rows[-1]
    xy = unique_scalar(last,"goal_xy_m")
    why = terminal_branch(last,xy.get("value"))
    flags = native["opportunities"]
    valid = bool(native["success"])
    if valid != (last["action"] == 0 and trace[-1]<radius):
        raise ValueError(f"Historical protocol mismatch for {uid}")
    if valid:
        direct = "protocol_success"
    elif last["action"] == 0:
        direct = "STOP_outside_protocol"
    elif native["at_budget"]:
        direct = "budget_no_STOP"
    else:
        direct = "ended_without_STOP_below_budget"
    def first_line(key):
        return next((e["lf"] for e in last["events"] if e["event"]==key), None)
    line = first_line("frontier_stop_all_floors") or first_line("frontier_stop_current_floor") or xy.get("lf")
    record = dict(episode_uid=uid,original_success=int(valid),logger=master["failure_reason"],
        stdout_path=master["stdout_path"],last_step=len(rows)-1,last_action=last["action"],mode=last["mode"],
        action_lf=last["action_line"],branch_evidence_lf=line,L1=direct,L2_terminal_branch=why,
        terminal_pre_viewpoint_m=trace[-2],terminal_post_viewpoint_m=trace[-1],policy_xy_m=xy.get("value"),
        radius_m=radius,ever_inside=flags["ever_inside"],first_in_step=flags["first_step"],last_in_step=flags["last_step"],
        min_viewpoint_m=flags["min_pre_m"],logged_internal_stop_flag=native["logged_policy_stop_called"],
        navigate_steps=n_nav,nav_steps_without_xy=missing_xy,nav_steps_without_bearing=missing_theta,
        near_forced_forward_steps=len(incident),near_forward_bearing_behind_steps=sum(i["behind"] is True for i in incident),
        near_forward_exit_steps=sum(i["moved_out_of_protocol"] for i in incident))
    return record, incident


def describe(records, incidents):
    ids = {r["episode_uid"] for r in records}
    near = [i for i in incidents if i["uid"] in ids]
    behind = [i for i in near if i["behind"] is True]
    branches = {}
    for name in sorted({r["L2_terminal_branch"] for r in records}):
        group = [r for r in records if r["L2_terminal_branch"] == name]
        ds = [r["terminal_pre_viewpoint_m"] for r in group]
        branches[name] = dict(n=len(group),ever_inside=sum(r["ever_inside"] for r in group),
             median_terminal_pre_m=median(ds),pre_at_least_3m=sum(v>=3 for v in ds),
             pre_distance_counts=Counter(category(v,r["radius_m"]) for v,r in zip(ds,group)),
             modes=Counter(r["mode"] for r in group))
    return dict(n=len(records),terminal=Counter(r["L1"] for r in records),branches=branches,
                navigate_steps=sum(r["navigate_steps"] for r in records),
                missing_nav_xy=sum(r["nav_steps_without_xy"] for r in records),
                missing_nav_bearing=sum(r["nav_steps_without_bearing"] for r in records),
                near_forward_steps=len(near),near_forward_episodes=len({i["uid"] for i in near}),
                near_forward_unknown_bearing=sum(i["behind"] is None for i in near),
                near_bearing_behind_steps=len(behind),near_bearing_behind_episodes=len({i["uid"] for i in behind}),
                near_bearing_behind_moved_farther_1cm=sum(i["post_viewpoint_m"]-i["pre_viewpoint_m"]>.01 for i in behind),
                near_bearing_behind_moved_closer_1cm=sum(i["pre_viewpoint_m"]-i["post_viewpoint_m"]>.01 for i in behind),
                near_forward_exit_steps=sum(i["moved_out_of_protocol"] for i in near),
                near_forward_exit_episodes=len({i["uid"] for i in near if i["moved_out_of_protocol"]}),
                near_forward_enter_steps=sum(i["entered_protocol"] for i in near))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index","geometry","timeline","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    with a.index.open(encoding="utf-8-sig",newline="") as f:
        master={r["episode_uid"]:r for r in csv.DictReader(f)}
    with a.geometry.open(encoding="utf-8") as f:
        replay={r["episode_uid"]:r for r in map(json.loads,f)}
    if master.keys()!=replay.keys():
        raise ValueError("Mismatched input cohorts")
    records, incidents, seen = [], [], set()
    with gzip.open(a.timeline,"rt",encoding="utf-8") as f:
        for line in f:
            obj=json.loads(line)
            uid=obj["episode_uid"]
            if uid in seen:
                raise ValueError(f"Repeated {uid}")
            seen.add(uid)
            rec, near=review(uid,master[uid],replay[uid],obj)
            records.append(rec)
            incidents.extend(near)
    if seen != master.keys():
        raise ValueError("Missing cohort episodes")
    a.out.mkdir(parents=True,exist_ok=False)
    for name, rows in (("terminal_evidence.csv",records),("near_forward.csv",incidents)):
        if rows:
            with (a.out/name).open("x",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    summary=dict(by_original_success={y:describe([r for r in records if r["original_success"]==y],incidents) for y in (0,1)},
        scope="Printed terminal branch under the audited policy. A legal viewpoint distance and an internal 2D goal distance are distinct. "
              "Nearby forward actions come from the active navigate rule with 0.6 < XY < 1.0. Physical collisions, candidate identity and intervention effects are unobserved.",
        sha256={str(f):checksum(f) for f in (a.index,a.geometry,a.timeline,Path(__file__))})
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print("audited",len(records),"episodes and",len(incidents),"near-target forward actions")


if __name__=="__main__":
    main()
