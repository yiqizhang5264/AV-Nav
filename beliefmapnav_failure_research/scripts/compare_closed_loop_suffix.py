"""Align completed observer traces at their common end and separately at the actual first gate."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from build_episode_index import checksum


def events(row,kind):
    return [e for e in row["events"] if e["kind"]==kind]


def position(r):
    return [r["xy"],r["floor"],[(v["camera"],v["camera_xyz"],v["gps_body_height"],v["floor"]) for v in r["views"]]]


def xyz(r):
    v,=[v for v in r["views"] if v["camera"]==0]
    return [*r["xy"],v["gps_body_height"]]


def hashes(r):
    return {v["camera"]:v.get("rgb_sha256") for v in r["views"]}


FIELDS={
    "issued_action":lambda r:r["action"],
    "mode":lambda r:r["mode"],
    "action_and_mode":lambda r:[r["action"],r["mode"]],
    "position_camera_translation_body_height_and_floor":position,
    "rgb_hash_availability_and_values":hashes,
    "logged_detector_summaries":lambda r:r.get("detectors",[]),
    "accepted_box_counts":lambda r:[(v["camera"],v["accepted_boxes"]) for v in r["views"]],
    "local_pointnav_goal_and_stop_permission":lambda r:[(v["goal"],v["allow_stop"]) for v in events(r,"pointnav")],
    "pointnav_network_output":lambda r:[v["action"] for v in events(r,"pointnav_network")],
    "goal_after_gate_and_control":lambda r:r["goal_after"],
    "class_lookup_goal_xy_before_gate":lambda r:[v["goal"] for v in events(r,"lookup")],
    "class_lookup_point_count":lambda r:[v["class_points"] for v in events(r,"lookup")],
    "near_count_attempts":lambda r:[r["counter"],r["attempts"]],
}


def arm(directory):
    def read(name):
        return json.loads((directory/name).read_text(encoding="utf-8"))
    launch=read("launch.json"); valid=read("validated.json")
    obs=directory/"observer.jsonl"; gates=directory/"gate.jsonl"
    with obs.open(encoding="utf-8") as f:
        head=json.loads(next(f)); rows=[json.loads(s) for s in f]
    with gates.open(encoding="utf-8") as f:
        gate=[json.loads(s) for s in f]
    uid=head["uid"]
    if (uid!=launch["uid"] or uid!=valid["uid"] or uid!=gate[0]["uid"] or not gate[-1]["completed"]
            or valid["steps"]!=len(rows) or len(rows)!=gate[-1]["steps"]
            or not all(r["t"]==i for i,r in enumerate(rows)) or read("exit.json")["returncode"]!=0
            or valid["stdout_sha256"]!=checksum(directory/"stdout.log")):
        raise ValueError("Incomplete or inconsistent arm")
    with (directory/"prefix.jsonl").open(encoding="utf-8") as f:
        prefix=json.loads(next(f))
        for line in f:
            footer=json.loads(line)
    if not footer.get("phase")=="footer":
        raise ValueError("Missing prefix snapshot footer")
    return rows,dict(directory=str(directory),uid=uid,arm=launch["arm"],n=len(rows),gate=gate[-1]["first_eligible_step"],
                     actions_count=dict(Counter(r["action"] for r in rows)),actions_sha256=hashlib.sha256(bytes(r["action"] for r in rows)).hexdigest(),
                     observer_sha256=checksum(obs),gate_sha256=checksum(gates),stdout_sha256=valid["stdout_sha256"],
                     prefix_footer=footer,limits=prefix["limits"])


def orientations(rows):
    # Modular heading/pitch equivalence is assessed separately from metric XY.
    # Net turn counts are enough for exactly cancelling inserted turns and do
    # not claim bit-identical simulated quaternions.
    yaw=pitch=0
    out=[]
    for r in rows:
        out.append((yaw,pitch))
        yaw+=int(r["action"]==2)-int(r["action"]==3)
        pitch+=int(r["action"]==4)-int(r["action"]==5)
    return out


def compare(a,b,onset):
    diff=len(b)-len(a)
    if diff<0 or onset is None or not 0<=onset<len(a):
        raise ValueError("Requires a common real gate and a nonshorter treatment sequence")
    if not all((a[i]["action"],a[i]["mode"])==(b[i]["action"],b[i]["mode"]) for i in range(onset)):
        raise ValueError("Pre-gate commands differ")
    fields={}
    for name,field in FIELDS.items():
        mismatch=[i for i,r in enumerate(a) if field(r)!=field(b[i+diff])]
        start=mismatch[-1]+1 if mismatch else 0
        fields[name]=dict(control_start=start,treatment_start=start+diff,steps=len(a)-start,
                          latest_mismatch_control_t=mismatch[-1] if mismatch else None,
                          mismatches_since_actual_gate=sum(i>=onset for i in mismatch))
    ya,yb=orientations(a),orientations(b)
    bad_yaw=[i for i in range(len(a)) if ya[i]!=yb[i+diff]]
    begin=bad_yaw[-1]+1 if bad_yaw else 0
    fields["net_commanded_turn_and_tilt_counts"]=dict(control_start=begin,treatment_start=begin+diff,
        steps=len(a)-begin,latest_mismatch_control_t=bad_yaw[-1] if bad_yaw else None,
        mismatches_since_actual_gate=sum(i>=onset for i in bad_yaw))
    rgb=Counter()
    differing_lookup=[]
    query_union=unilateral=0
    for i in range(onset,len(a)):
        h,j=hashes(a[i]),hashes(b[i+diff])
        for cam in sorted(h.keys()|j.keys()):
            left,right=h.get(cam),j.get(cam)
            key="both_missing" if left is None and right is None else (
                "one_missing" if left is None or right is None else "both_equal" if left==right else "both_different")
            rgb[key]+=1
        left,=[e["goal"] for e in events(a[i],"lookup")]
        right,=[e["goal"] for e in events(b[i+diff],"lookup")]
        query_union+=int(left is not None or right is not None)
        unilateral+=int((left is None)!=(right is None))
        if left is not None and right is not None and left!=right:
            differing_lookup.append(dict(control_t=i,treatment_t=i+diff,delta_m=math.dist(left,right)))
    def forward(rows,angles):
        out=[]
        for i,r in enumerate(rows):
            if r["action"]!=1:
                continue
            if i+1>=len(rows):
                raise ValueError("Missing successor position after a final forward command")
            out.append((i,xyz(r),xyz(rows[i+1]),angles[i]))
        return out
    fa,fb=forward(a,ya),forward(b,yb)
    def edges(items):
        return [(pre,post) for _,pre,post,_ in items]
    def angular(items):
        return [ang for _,_,_,ang in items]
    def displacement(items):
        return sum(math.dist(pre,post) for _,pre,post,_ in items)
    changed=b[onset:onset+diff]
    return dict(treatment_minus_control_steps=diff,earliest_gate=onset,fields=fields,
                actual_branch_alignment=dict(control_start=onset,treatment_start=onset+diff,steps=len(a)-onset,
                    equal_prefix_steps=onset,equal_issued_action_mode_after_removing_interval=
                    fields["action_and_mode"]["mismatches_since_actual_gate"]==0,
                    omitted_treatment_steps=[dict(t=r["t"],mode=r["mode"],action=r["action"],xyz=xyz(r)) for r in changed],
                    rgb_return_coverage_by_camera_frame=dict(rgb),
                    query_with_any_goal_steps=query_union,query_with_one_arm_only=unilateral,
                    different_nonempty_queries=differing_lookup,
                    paired_navigation_bearings_available=sum(bool(events(a[i],"navigation")) and
                       bool(events(b[i+diff],"navigation")) for i in range(onset,len(a)))),
                all_forward_commands=dict(control_n=len(fa),treatment_n=len(fb),ordered_xyz_edges_exact=edges(fa)==edges(fb),
                     net_commanded_headings_and_tilts_exact=angular(fa)==angular(fb),
                     n_nonzero_control=sum(pre!=post for _,pre,post,_ in fa),n_nonzero_treatment=sum(pre!=post for _,pre,post,_ in fb),
                     sum_recorded_edge_lengths_m=[displacement(fa),displacement(fb)]),
                end_xyz=[xyz(a[-1]),xyz(b[-1])])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("control","treatment","paired_report","out"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    a,ma=arm(args.control.resolve()); b,mb=arm(args.treatment.resolve())
    report=json.loads(args.paired_report.read_text(encoding="utf-8"))
    pair,=[r for r in report["episodes"] if r["episode_uid"]==ma["uid"]]
    if (ma["uid"]!=mb["uid"] or ma["arm"]!="control" or mb["arm"]!="treatment" or ma["gate"]!=mb["gate"]
            or pair["status"] not in {"matched_gate","prefix_mismatch"}):
        raise ValueError("Arm identity, eligibility timing or completed report mismatch")
    for m in (ma,mb):
        reference=pair["arms"][m["arm"]]
        if reference["files_sha256"]["observer"]!=m["observer_sha256"] or reference["actions_sha256"]!=m["actions_sha256"]:
            raise ValueError("Wrong paired report for these trajectories")
    data=compare(a,b,ma["gate"])
    data.update(uid=ma["uid"],arms=[ma,mb],pair_status=pair["status"],
                comparison_scope="descriptive alignment only" if pair["status"]!="matched_gate" else "matched prefix and observed continuation",
                prefix_first_difference=pair.get("prefix",{}).get("first_difference"),
                reported_path_m=[pair["arms"][m["arm"]]["outcome"]["path_m"] for m in (ma,mb)],
                report_sha256=checksum(args.paired_report),script_sha256=checksum(Path(__file__)),
                limits="Reported XY/XYZ are observer values, some rounded to six decimals. Only captured image digests "
                "can verify raw RGB. Absent digests do not establish equality. Equal commands and initial orientation "
                "imply matching commanded heading, not bitwise observed quaternions. The rich prefix stops at the gate; "
                "the post-branch hidden state and complete frontiers are not recorded. A mode/action suffix can extend "
                "earlier than the aligned post-gate suffix because the actions repeat.")
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(data["all_forward_commands"]))


if __name__=="__main__":
    main()
