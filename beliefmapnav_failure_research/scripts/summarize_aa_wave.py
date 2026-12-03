"""Produce a shareable numeric handoff from the six completed sentinel runs and source-mask checks."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from build_episode_index import checksum


UIDS=("bxsVRursffK:83","bxsVRursffK:56")
ARMS=("A0","A1","L")


def keep(row,keys):
    return {k:row[k] for k in keys if k in row}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def add_input(path,label,digests):
    if label in digests:
        raise ValueError(f"Repeated input {label}")
    digests[label]=checksum(path)
    return load(path)


def compare_summary(report):
    if not report["complete"] or set(report["episodes"])!=set(UIDS):
        raise ValueError("The handoff requires both frozen cases and all six completed runs")
    episodes={}
    for uid,case in report["episodes"].items():
        trajectories={}
        if set(case["trajectories"])!=set(("H",*ARMS)) or case["missing_arms"]:
            raise ValueError(f"Missing or unexpected trajectories at {uid}")
        for arm,run in case["trajectories"].items():
            if not run["complete"]:
                raise ValueError(f"Rejected input arm {uid}/{arm}")
            traj=keep(run["metrics"],("success","spl","soft_spl","distance_to_goal","target_detected","traveled_stairs"))
            traj.update(steps=run["steps"],actions_sha256=run["actions_sha256"],
                invalidations=[keep(e,("step","mode","action","invalidation_lf","canonical_sequence",
                                        "current_printed_counter")) for e in run["invalidations"]])
            trajectories[arm]=traj
        comparisons={}
        for key,pair in case["comparisons"].items():
            first={}
            for field,value in pair["first_divergence"].items():
                first[field]=None if value is None else keep(value,
                    ("step","kind","left","right") if field in ("action","mode") else ("step","kind"))
            comparisons[key]=dict(first_divergence=first,delta_steps=pair["delta_steps"],
                                   success_delta=pair["success_delta"],spl_delta=pair["spl_delta"])
        episodes[uid]=dict(trajectories=trajectories,comparisons=comparisons)
    return episodes


def source_summary(summary,source_rows,semantic,arm_dir,trace_sha,action_sha):
    uid=summary["uid"]
    withdrawals=summary["L_withdrawals"]
    selected={i for w in withdrawals for i in w["source_ids"]}
    masks={s["source_id"]:s for s in source_rows}
    if len(masks)!=len(source_rows) or len(masks)!=summary["distinct_masks"] or not selected<=masks.keys():
        raise ValueError(f"Source identity mismatch for {uid}")
    observations={}
    if semantic is not None:
        if (semantic["uid"]!=uid or Path(semantic["arm_directory"]).resolve()!=arm_dir.resolve()
                or semantic["source_trace_sha256"]!=trace_sha or semantic["actual_L_action_sha256"]!=action_sha
                or semantic["withdrawal_count"]!=len(withdrawals)):
            raise ValueError("Semantic result refers to a different trajectory")
        for row in semantic.get("results",[]):
            sid=row["source_id"]
            if (sid in observations or sid not in selected or row["step"]!=masks[sid]["step"] or
                    row["withdrawal_steps"]!=[w["step"] for w in withdrawals if sid in w["source_ids"]]):
                raise ValueError("Duplicate or different semantic source")
            if row["mask_sha256"]!=masks[sid]["mask"]["binary_sha256"]:
                raise ValueError("Semantic mask checksum differs from the sampled source")
            ov=row["overlap"]
            if ov is None:
                if not row["reasons"]:
                    raise ValueError("Unreleased semantic comparison lacks a reason")
                observations[sid]=dict(status="unknown",reasons=row["reasons"])
            else:
                n=ov["mask_pixels"]; valid=ov["legal_instance_pixels"]
                if (row["reasons"] or n!=masks[sid]["mask_pixels"] or n<=0 or not 0<=valid<=n or
                        not math.isclose(ov["legal_fraction_of_mask"],valid/n) or
                        sum(i["mask_intersection"] for i in ov["by_instance"])!=valid):
                    raise ValueError("Invalid released pixel-overlap counts")
                observations[sid]=dict(status="measured",**keep(ov,("mask_pixels","legal_instance_pixels",
                    "other_known_pixels","unmapped_or_background_pixels","legal_fraction_of_mask","by_instance")))
        for row in semantic["omitted"]:
            sid=row["source_id"]
            if sid in observations or sid not in selected or row["step"]!=masks[sid]["step"]:
                raise ValueError("Invalid omitted semantic source")
            observations[sid]=dict(status="unknown",reasons=[row["reason"]])
        if set(observations)!=selected:
            raise ValueError("Semantic selection omitted sources without an explanation")
    summaries=[]
    for sid in sorted(selected):
        s=masks[sid]
        item=keep(s,("source_id","step","index","label","score","mask_pixels","snapshot_verified"))
        item.update(withdrawal_steps=[w["step"] for w in withdrawals if sid in w["source_ids"]],
                    mask_sha256=s["mask"]["binary_sha256"],floor=s["view"]["floor"],
                    written_rows=sum(w["rows"] for w in s["writes"]),
                    semantic=observations.get(sid,dict(status="unknown",reasons=["semantic_result_not_supplied"])))
        summaries.append(item)
    return dict(distinct_masks=summary["distinct_masks"],verified_masks=summary["mask_snapshots_verified"],
                historical_common_action_prefix=summary["initial_equal_action_count"],
                withdrawal_counts_by_branch=dict(Counter(e["reason"] for e in withdrawals)),
                mask_measurement_counts=dict(Counter(s["semantic"]["status"] for s in summaries)),
                withdrawal_events=[keep(e,("step","lf","reason","count_before_reset","attempts","class_points_before",
                    "map_floor_at_lookup","source_ids","source_ages_steps","live_rows_at_reset","next_navigate_step",
                    "action_prefix_equal_before_event")) for e in withdrawals],withdrawn_sources=summaries,
                semantic_result_supplied=semantic is not None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison",type=Path)
    p.add_argument("paired",type=Path,help="Completed paired_02 directory containing status and six arms")
    p.add_argument("output",type=Path)
    p.add_argument("--sources",type=Path,nargs=2,required=True,help="Two source audit directories, one per L arm")
    p.add_argument("--semantic",type=Path,action="append",default=[],help="Optional probe_aa_source_instances output, repeat per UID")
    a=p.parse_args(); digests={}
    comp=add_input(a.comparison,"comparison",digests)
    episodes=compare_summary(comp)
    paired=a.paired.resolve(); exp=paired.parent
    status=add_input(paired/"status.json","supervisor",digests)
    plan=add_input(exp/"plan.json","plan",digests)
    expected={f"ep{u.split(':')[1]}_{arm}" for u in UIDS for arm in ARMS}
    if (status["status"]!="finished" or set(status["completed"])!=expected or len(status["completed"])!=6):
        raise ValueError("Supervisor has not verified all six completed arms")
    runtime=dict(elapsed_worker_seconds=0,issued_actions=0,
                 elapsed_paired_wall_seconds=status["finish_unix"]-status["start_unix"],
                 elapsed_since_budget_start_seconds=status["finish_unix"]-plan["budget_start"],
                 approved_seconds=plan["wall_limit_seconds"],supervisor_commit=status["harness_commit"])
    services={}
    for f in sorted((exp/"services").glob("*.json")):
        j=add_input(f,"service/"+f.name,digests)
        services[f.stem]=keep(j,("gpu","port","fraction","snapshot","service_source_commit","module_sha256","script_sha256","reason"))
        services[f.stem]["listed_in_supervisor_stopped_services"]=j.get("pid") in status.get("stopped_services",[])
    services["worker_ports"]=keep(plan["env"],("GROUNDING_DINO_PORT","SAM_PORT","YOLOV7_PORT","BLIP2ITM_PORT"))
    services["requested_llm_model"]=plan["env"].get("BELIEFMAPNAV_LLM_MODEL")
    digests["policy_archive_manifest"]=checksum(exp/"source_manifest.json")
    first_attempt=exp/"arms/ep83_A0/exit.json"
    if first_attempt.is_file():
        runtime["prior_separate_attempt"]=keep(add_input(first_attempt,"prior_attempt/exit",digests),("returncode","elapsed_seconds"))
    semantic={}
    for f in a.semantic:
        j=load(f);uid=j["uid"]
        if uid not in UIDS or uid in semantic:
            raise ValueError("Unknown or repeated semantic result")
        semantic[uid]=add_input(f,uid+"/semantic",digests)
    source_reports={}
    for d in a.sources:
        uid=load(d/"summary.json")["uid"]
        if uid not in UIDS or uid in source_reports:
            raise ValueError("Unexpected source audit")
        source_reports[uid]=(add_input(d/"summary.json",uid+"/source_summary",digests),
                             add_input(d/"sources.json",uid+"/source_masks",digests))
    if set(source_reports)!=set(UIDS):
        raise ValueError("Both source audits are required")
    for uid,e in episodes.items():
        for arm in ARMS:
            run=comp["episodes"][uid]["trajectories"][arm]
            directory=paired/f"ep{uid.split(':')[1]}_{arm}"
            if directory!=Path(run["path"]).resolve():
                raise ValueError(f"Run path mismatch {uid}:{arm}")
            valid=add_input(directory/"validated.json",f"{uid}/{arm}/validated",digests)
            end=add_input(directory/"exit.json",f"{uid}/{arm}/exit",digests)
            launch=add_input(directory/"launch.json",f"{uid}/{arm}/launch",digests)
            t=e["trajectories"][arm]
            if (valid["steps"]!=t["steps"] or valid["uid"]!=uid or valid["success"]!=t["success"] or
                    valid["stdout_sha256"]!=run["stdout_sha256"] or end!=run["exit"] or end["returncode"]!=0
                    or launch["uid"]!=uid or launch["arm"]!=arm):
                raise ValueError("Completed trajectory/validation mismatch")
            t.update(elapsed_seconds=end["elapsed_seconds"],failure_label=valid["failure_reason"],
                     stdout_sha256=valid["stdout_sha256"],policy_sha256=launch["policy_sha256"],gpu=launch["physical_gpu"])
            runtime["elapsed_worker_seconds"]+=end["elapsed_seconds"]
            runtime["issued_actions"]+=valid["steps"]
        sr,masks=source_reports[uid]
        L=comp["episodes"][uid]["trajectories"]["L"]
        arm_dir=Path(L["path"]); trace_sha=L["observer"]["sha256"]
        trace_digests=[h for name,h in sr["sha256"].items() if Path(name).name=="observer.jsonl"]
        stdout_digests=[h for name,h in sr["sha256"].items() if Path(name).name=="stdout.log"]
        if sr["steps"]!=L["steps"] or trace_digests!=[trace_sha] or stdout_digests!=[L["stdout_sha256"]]:
            raise ValueError("Source audit does not correspond to the verified L arm")
        e["candidate_audit"]=source_summary(sr,masks,semantic.get(uid),arm_dir,trace_sha,L["actions_sha256"])
    report=dict(episodes=episodes,matched_outcomes=comp["matched_outcomes"],runtime=runtime,services=services,
                input_sha256=digests,scope="Case-level replication outcomes. Source masks identify segmentations, not all retained 3-D points.")
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")
    print("wrote",a.output,a.output.stat().st_size,"bytes")


if __name__=="__main__":
    main()
