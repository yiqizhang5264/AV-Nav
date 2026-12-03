"""Trace arm-specific candidate rejection, reacquisition and termination after a once-only gate."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from audit_aa_blacklist_gate import DISTANCE_MARGIN, RADIUS, STABLE
from audit_terminal_controller import terminal_branch, unique_scalar
from build_episode_index import checksum
from report_closed_loop_gate import historical, incomplete, read_json, validate_arm


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def relation(current, onset, anchor):
    if onset is None or current["xy"] is None:
        return dict(label="no_branch_reference_or_candidate")
    d=math.dist(current["xy"],onset["xy"])
    da=math.dist(current["xy"],anchor["xy"])
    same=sorted(set(current["source_ids"]) & set(onset["source_ids"]))
    if current["floor"]!=onset["floor"]:
        label="different_floor"
    elif same:
        label="shares_selected_segmentation_source"
    elif abs(d-STABLE)<=DISTANCE_MARGIN or abs(da-RADIUS)<=DISTANCE_MARGIN:
        label="rounding_ambiguous"
    elif d<STABLE:
        label="near_onset_xy_without_shared_selected_source"
    elif da<RADIUS:
        label="different_point_in_onset_blacklist_disk"
    else:
        label="outside_onset_blacklist_disk"
    return dict(label=label,xy_distance_to_onset_m=d,xy_distance_to_onset_anchor_m=da,
                shared_selected_source_ids=same)


def decision(row,sources):
    lookups=[e for e in row["events"] if e["kind"]=="lookup"]
    if len(lookups)!=1:
        raise ValueError(f"Expected one lookup at {row['t']}")
    q=lookups[0]
    ids=[] if q["source"] is None else q["source"]["source_ids"]
    for e in row["events"]:
        if e["kind"]=="mask":
            sid=e["source"]
            if sid in sources:
                raise ValueError("Reused segmentation source ID")
            view,=[v for v in row["views"] if v["camera"]==e["camera"]]
            sources[sid]=dict(id=sid,step=row["t"],label=e["label"],score=e["score"],floor=view["floor"],
                              rgb_sha256=view.get("rgb_sha256"),mask_sha256=e["mask"]["binary_sha256"],writes=[])
        elif e["kind"]=="append":
            sources[e["source"]]["writes"].append(dict(t=row["t"],rows=e["after"]-e["before"],trusted=e["trusted"]))
    if any(s not in sources for s in ids):
        raise ValueError("Unknown source selected by lookup")
    return dict(t=row["t"],action=row["action"],mode=row["mode"],floor=q["floor"],
                xy=q["goal"],source_ids=ids,class_points=q["class_points"],
                accepted_boxes=sum(v["accepted_boxes"] for v in row["views"]),
                markers=[e["kind"] for e in row["events"]])


def gate_timeline(rows,gate):
    sources={}
    decisions=[decision(r,sources) for r in rows]
    hits=[e for e in gate if e["kind"]=="spatial_gate"]
    outcomes={e["t"]:e for e in gate if e["kind"]=="gate_outcome"}
    anchors={e["t"]:e for e in gate if e["kind"]=="insert"}
    first=next((h for h in hits if h["first_eligible"]),None)
    t0=None if first is None else first["t"]
    onset=None if first is None else decisions[t0]
    anchor=None if first is None else dict(xy=anchors[first["anchor_t"]]["goal"],t=first["anchor_t"])
    prefix=decisions if onset is None else decisions[:t0]
    reasons=Counter(h["eligibility"] for h in hits if t0 is None or h["t"]<t0)
    prefix_steps=[{k:r[k] for k in ("t","action","mode","floor","xy","source_ids","accepted_boxes")}
                  for r in prefix]
    prefix_marks=Counter(k for r in prefix for k in r["markers"])
    pre=dict(decisions=len(prefix),first_t=0 if prefix else None,last_t=prefix[-1]["t"] if prefix else None,
             modes=dict(Counter(r["mode"] for r in prefix)),steps_with_boxes=sum(r["accepted_boxes"]>0 for r in prefix),
             steps_with_selected_target=sum(r["xy"] is not None for r in prefix),
             events=dict(prefix_marks),spatial_hit_conditions=dict(reasons),ordered_steps=prefix_steps)
    nav=[]
    for r in decisions:
        if (t0 is None or r["t"]>=t0) and r["mode"]=="navigate":
            if r["xy"] is None:
                raise ValueError("Navigation with no associated lookup")
            rel=relation(r,onset,anchor)
            if not nav or r["t"]!=nav[-1]["last"]+1:
                nav.append(dict(first=r["t"],last=r["t"],length=0,first_source_ids=r["source_ids"],
                                first_xy=r["xy"],first_relation=rel,relation_counts=Counter()))
            run=nav[-1]
            run["length"]+=1
            run["last"]=r["t"]
            run["relation_counts"][rel["label"]]+=1
    for run in nav:
        after=run["last"]+1
        run["next_mode"]=decisions[after]["mode"] if after<len(rows) else None
    def details(hit):
        t=hit["t"]
        r=decisions[t]
        if r["xy"] is None or math.dist(r["xy"],hit["goal"])>DISTANCE_MARGIN:
            raise ValueError(f"Spatial gate and selected lookup differ at {t}")
        return dict(t=t,steps_from_onset=None if t0 is None else t-t0,first=hit["first_eligible"],
                    release=hit["release"],qualified=hit["qualifies"],eligibility=hit["eligibility"],
                    anchor_t=hit["anchor_t"],mode=r["mode"],action=r["action"],goal=r["xy"],floor=r["floor"],
                    class_points=r["class_points"],selected_sources=[sources[s] for s in r["source_ids"]],
                    ages_in_steps=[t-sources[s]["step"] for s in r["source_ids"]],
                    support=hit["sample"],prior_support=hit["witness"],outcome=outcomes[t],relation=relation(r,onset,anchor))
    all_hits=[details(h) for h in hits]
    again=[h for h in all_hits if t0 is not None and h["t"]>t0]
    if onset is None:
        if not anchors:
            zero="no_blacklist_entry_inserted"
        elif not hits:
            zero="insertions_without_a_spatial_hit"
        else:
            zero="spatial_hits_without_qualifying_pair"
    else:
        zero=None
    starts_in_navigation=onset is not None and onset["mode"]=="navigate"
    immediate=nav[0]["length"] if starts_in_navigation else 0
    reentry=None if onset is None else next((n for n in nav if n["first"]>t0),None)
    return dict(first_eligible_step=t0,zero_trigger_description=zero,pre_eligibility=pre,
                first_gate=None if first is None else next(h for h in all_hits if h["t"]==t0),
                source_at_first_gate=[] if onset is None else [sources[s] for s in onset["source_ids"]],
                insertions=list(anchors.values()),spatial_hits_all=all_hits,
                first_rehit_step=again[0]["t"] if again else None,
                subsequent_spatial_hits=None if onset is None else len(again),subsequent_spatial_hit_steps=[h["t"] for h in again],
                subsequent_relation_counts=dict(Counter(h["relation"]["label"] for h in again)),
                navigation_runs_from_first_or_whole_if_zero=nav,
                uninterrupted_navigate_steps_at_first_gate=None if t0 is None else immediate,
                first_reentry_after_gate_or_after_its_initial_run=reentry)


def describe(directory, master, native, report_rows):
    launch=read_json(directory/"launch.json")
    uid,arm=launch["uid"],launch["arm"]
    full=validate_arm(directory,uid,arm,master,native)
    rich=read_lines(directory/"observer.jsonl")[1:]
    gate=read_lines(directory/"gate.jsonl")
    timeline=gate_timeline(rich,gate[1:-1])
    prefix_status="unassessed"
    for entry in report_rows:
        if entry["episode_uid"]!=uid:
            continue
        reviewed=entry["arms"].get(arm,{})
        if reviewed.get("files_sha256")==full["files_sha256"] and Path(reviewed["directory"]).resolve()==directory:
            if prefix_status!="unassessed" and prefix_status!=entry["status"]:
                raise ValueError("Conflicting pair reports")
            prefix_status=entry["status"]
            expected = reviewed["outcome"]
            observed = full["outcome"]
            if any(observed[k] != expected[k] for k in observed if k != "path_m"):
                raise ValueError("Terminal metrics disagree with the linked pair report")
            observed["path_m"] = expected["path_m"]
    last=full["rows"][-1]
    xy=unique_scalar(last,"goal_xy_m")
    ending=terminal_branch(last,xy.get("value"))
    exact=[e for e in rich[-1]["events"] if e["kind"] in ("pointnav_stop","pointnav_network")]
    terminal=dict(t=last["policy_step"],mode=last["mode"],action=last["action"],action_log_line=last["action_line"],
                  controller_branch=ending,printed_goal_xy_m=xy.get("value"),pointnav_events=exact,
                  printed_terminal_events=last["events"],**full["outcome"])
    if terminal["success"]:
        terminal["observed_termination"]="protocol_success"
    elif last["action"]==0:
        terminal["observed_termination"]="unsuccessful_STOP"
    else:
        from runtime_summary import extract_config
        flat,_=extract_config(directory/"stderr.log")
        budget=flat["habitat.environment.max_episode_steps"]
        terminal["max_episode_steps"]=budget
        terminal["observed_termination"]="ended_at_step_budget" if len(rich)==budget else "ended_without_STOP_below_or_outside_budget"
    return dict(uid=uid,arm=arm,directory=str(directory),verified=True,pair_status=prefix_status,
                comparison_scope="matched_branch_description" if prefix_status=="matched_gate" and
                timeline["first_eligible_step"] is not None else "individual_arm_only",
                terminal=terminal,files_sha256=dict(full["files_sha256"],validated=checksum(directory/"validated.json"),
                    final_result=checksum(directory/"final_result.txt")),**timeline)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--arm",type=Path,action="append",required=True)
    p.add_argument("--pair-report",type=Path,action="append",default=[])
    p.add_argument("--compact",action="store_true",help="Omit the full pre-gate action list and repeated copies of hit sources.")
    a=p.parse_args()
    directories=[d.resolve() for d in a.arm]
    if len(set(directories))!=len(directories):
        raise ValueError("Duplicate arm directory")
    uids={read_json(d/"launch.json")["uid"] for d in directories if (d/"launch.json").exists()}
    masters,natives=historical(a.root,uids) if uids else ({},{})
    paired=[r for path in a.pair_report for r in read_json(path)["episodes"]]
    arms=[]
    for d in directories:
        try:
            uid=read_json(d/"launch.json")["uid"]
            unit = describe(d,masters[uid],natives[uid],paired)
            if a.compact:
                del unit["pre_eligibility"]["ordered_steps"]
                unit["spatial_hits_all"] = [
                    {k:h[k] for k in ("t","release","eligibility","anchor_t","mode","action","relation")}
                    for h in unit["spatial_hits_all"]
                ]
            arms.append(unit)
        except (OSError,ValueError,RuntimeError,IndexError,KeyError,TypeError) as exc:
            arms.append(dict(incomplete(d),status="incomplete_or_unverified",comparison_scope="individual_arm_only",error=str(exc)))
    report=dict(arms=arms,script_sha256=checksum(Path(__file__)),pair_reports={str(p):checksum(p) for p in a.pair_report},
        meaning="XY labels describe proximity to the onset lookup and its unique blacklist entry. "
        "Different segmentation source IDs can describe the same physical instance. "
        "Navigation runs count consecutive issued decisions in mode navigate, including STOP. "
        "The first return requires a new run strictly after the onset decision. "
        "With zero eligibility the prefix covers the entire arm; subsequent events are undefined.")
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print([(r.get("uid"),r.get("arm"),r.get("first_eligible_step"),r.get("first_rehit_step"),r.get("error")) for r in arms])
    return int(any(not r.get("verified") for r in arms))


if __name__=="__main__":
    raise SystemExit(main())
