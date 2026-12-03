"""Compare the two frozen sentinel histories to independent closed-loop replicas and their observer."""
import argparse
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path

from audit_module_events import event
from build_episode_index import FAILED, checksum, close_yaw, heading, results
from screen_endpoints import STEP


ARMS = ("A0", "A1", "L")
COMPARISONS = (("H","A0"),("H","A1"),("H","L"),("A0","A1"),("A0","L"),("A1","L"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_stdout(path):
    """Also retain completed decisions if a worker exited before the terminal metrics."""
    rows, pending, stats, named_failures = [], [], [], []
    with path.open("rb") as f:
        for lf,line in enumerate(f,1):
            line = line.strip()
            if line.startswith(b"Step:"):
                m = STEP.fullmatch(line)
                if not m or int(m[1])!=len(rows) or int(m[3]) not in range(6) or stats:
                    raise ValueError(f"Invalid step marker at {path}:{lf}")
                rows.append(dict(policy_step=len(rows),mode=m[2].decode(),action=int(m[3]),action_line=lf,events=pending))
                pending = []
            elif line.startswith(b"Reach_stair_centroid:") and rows:
                value = line.split(b":",1)[1].strip()
                if value in (b"True",b"False"):
                    rows[-1]["events"].append(dict(event="stair_centroid_post",value=value==b"True",lf=lf))
            elif line.startswith(b"episode_stats:"):
                stats.append(ast.literal_eval(line.split(b":",1)[1].strip().decode()))
            elif line.startswith(b"Episode "):
                found = FAILED.fullmatch(line.decode(errors="replace"))
                if found:
                    named_failures.append(found.groups())
            elif not stats:
                found = event(line)
                if found:
                    pending.append(dict(event=found[0],value=found[1],lf=lf))
    return rows,stats,named_failures


def invalidations(rows):
    report, previous = [], None
    for row in rows:
        last_positive = current = None
        for e in row["events"]:
            if e["event"]=="map_post_true":
                last_positive=e["lf"]
            elif e["event"]=="near_navigation_counter":
                current=(row["policy_step"],int(e["value"]),e["lf"])
            elif e["event"]=="goal_invalidation":
                report.append(dict(step=row["policy_step"],mode=row["mode"],action=row["action"],invalidation_lf=e["lf"],
                    preceding_map_true_lf=last_positive,previous_printed_counter=previous,current_printed_counter=current,
                    ordered_20_to_21=bool(previous and current and previous[1]==20 and current[1]==21),
                    previous_step_printed_20=bool(previous and previous[1]==20 and previous[0]==row["policy_step"]-1),
                    canonical_sequence=bool(previous and current and previous[1]==20 and current[1]==21 and
                        last_positive and last_positive<current[2] and row["mode"]=="explore")))
        if current:
            previous=current
    return report


def observer_report(path,uid,policy_sha,rows):
    if not path.is_file():
        return dict(valid=False,errors=["observer.jsonl missing"],observed_steps=0)
    errors=[]
    observed=0
    noteworthy=[]
    sources={}
    with path.open(encoding="utf-8") as f:
        header=json.loads(next(f,"null"))
        if not isinstance(header,dict) or (header.get("schema"),header.get("uid"),
                header.get("source_sha256",{}).get("vlfm.policy.base_objectnav_policy"))!=(1,uid,policy_sha):
            errors.append("invalid observer header")
        for line in f:
            o=json.loads(line)
            if observed>=len(rows):
                errors.append(f"extra observer step {o.get('t')}")
            else:
                r=rows[observed]
                if (o.get("t"),o.get("mode"),o.get("action"))!=(r["policy_step"],r["mode"],r["action"]):
                    errors.append(f"observer/issued decision mismatch at ordinal {observed}")
                if not isinstance(o.get("events"),list):
                    errors.append(f"missing event list at {observed}")
                else:
                    marks=[e["kind"] for e in o["events"]]
                    if "lookup" not in marks:
                        errors.append(f"missing per-cycle candidate lookup at {observed}")
                    actual_resets = sum(k in ("near_limit","attempt_limit") for k in marks)
                    printed_resets = sum(e["event"]=="goal_invalidation" for e in r["events"])
                    if actual_resets!=printed_resets:
                        errors.append(f"observer/printed explicit invalidation mismatch at {observed}")
                    for e in o["events"]:
                        if e["kind"]=="mask":
                            k=e["source"]
                            if k in sources:
                                errors.append(f"duplicate mask source {k} at {observed}")
                            sources[k]=dict(step=observed,observer_lf=observed+2,floor=o.get("floor"),
                                            mask=e,appends=[])
                        if e["kind"]=="append":
                            k=e["source"]
                            if k not in sources:
                                errors.append(f"append without preceding source mask {k} at {observed}")
                            else:
                                sources[k]["appends"].append(dict(step=observed,append=e))
                    if actual_resets or printed_resets:
                        selected_ids=set()
                        for e in o["events"]:
                            if e["kind"] in ("near_limit","attempt_limit") and isinstance(e.get("best"),dict):
                                selected_ids.update(e["best"]["source_ids"])
                        if selected_ids.difference(sources):
                            errors.append(f"unresolved invalidated target source at {observed}")
                        noteworthy.append(dict(step=observed,mode=r["mode"],action=r["action"],floor=o.get("floor"),
                            observer_lf=observed+2, action_lf=r["action_line"],
                            sites=[e for e in o["events"] if e["kind"] in ("lookup","near_limit","attempt_limit","reset_done")],
                            selected_mask_lineage=[sources[i] for i in sorted(selected_ids) if i in sources]))
            observed+=1
    if observed!=len(rows):
        errors.append(f"observer has {observed} decisions, stdout has {len(rows)}")
    return dict(valid=not errors,errors=errors,observed_steps=observed,at_invalidations=noteworthy,sha256=checksum(path))


def replay(path,master,historical):
    launch=read_json(path/"launch.json")
    uid,arm=launch["uid"],launch["arm"]
    if uid!=master["episode_uid"] or arm not in ARMS or not launch.get("run_requested"):
        raise ValueError(f"Unexpected arm in {path}")
    sel=read_json(path/"selected.json")
    if (sel["uid"]!=uid or str(sel["episode_id"])!=master["episode_id"] or
            Path(sel["scene_id"]).name.split(".")[0]!=master["scene_id"] or sel["category"]!=master["target_category"] or
            sel["global_index"]!=int(master["global_index"]) or sel["episode_sha256"]!=master["dataset_row_sha256"] or
            launch["policy_sha256"]!=master["policy_sha256"] or sel["seed"]!=100 or
            sel["start_position"]!=json.loads(master["start_position_json"]) or
            sel["start_rotation"]!=json.loads(master["start_rotation_json"]) or
            sel["dataset_sha256"]!=historical["dataset_sha256"] or sel["goals_key"]!=historical["goals_key"] or
            sel["config_block_sha256"]!=historical["config_sha256"]):
        raise ValueError(f"Historical dataset, start, version or seed mismatch at {path}")
    errors=[]
    stdout=path/"stdout.log"
    rows,stats,failures=read_stdout(stdout) if stdout.is_file() else ([],[],[])
    outcome=None
    metrics_path=path/"final_result.txt"
    exit_path=path/"exit.json"
    end=read_json(exit_path) if exit_path.is_file() else {}
    if end.get("returncode")!=0:
        errors.append(f"worker exit={end.get('returncode')}")
    if not rows:
        errors.append("no issued actions")
    if metrics_path.is_file():
        try:
            rec=results(metrics_path)
        except (ValueError,TypeError,SyntaxError,KeyError) as ex:
            errors.append(f"invalid terminal result: {ex}")
            rec=[]
        if len(rec)!=1 or stats!=[rec[0]["metrics"]]:
            errors.append("terminal results and stdout disagree")
        else:
            outcome=rec[0]["metrics"]
            if "start_yaw" not in outcome or not close_yaw(outcome["start_yaw"],heading(sel["start_rotation"])):
                errors.append("historical start yaw does not match terminal metrics")
            expected=[] if outcome["success"] else [(master["episode_id"],master["scene_id"],rec[0]["failure_reason"])]
            if failures!=expected:
                errors.append("runtime failure identity inconsistent with selected episode")
    else:
        errors.append("no terminal result")
    rich=path/"observer.jsonl"
    obs=None
    policy_complete=not errors
    if arm=="L":
        try:
            obs=observer_report(rich,uid,master["policy_sha256"],rows)
        except (ValueError,TypeError,KeyError) as ex:
            obs=dict(valid=False,errors=[f"invalid observer stream: {ex}"])
        if not obs["valid"]:
            errors.extend(obs["errors"])
    elif rich.exists() or launch.get("observer_sha256"):
        errors.append("unexpected observer in original arm")
    return dict(rows=rows,metrics=outcome,policy_complete=policy_complete,complete=not errors,errors=errors,observer=obs,
                exit=end,path=str(path),selected_sha256=checksum(path/"selected.json"),
                stdout_sha256=checksum(stdout) if stdout.is_file() else None)


def value(row,kind):
    if kind in ("action","mode"):
        return row[kind]
    if kind=="event_names":
        return [e["event"] for e in row["events"]]
    return [(e["event"],e["value"]) for e in row["events"]]


def divergence(a,b,field):
    for i,(x,y) in enumerate(zip(a,b)):
        left,right=value(x,field),value(y,field)
        if left!=right:
            return dict(step=i,kind="different_values",left=left,right=right,left_lf=x["action_line"],right_lf=y["action_line"])
    if len(a)!=len(b):
        return dict(step=min(len(a),len(b)),kind="length_or_partial_run",left_steps=len(a),right_steps=len(b))
    return None


def compare(records):
    pairs={}
    for left,right in COMPARISONS:
        if left not in records or right not in records:
            continue
        a,b=records[left],records[right]
        complete=a["complete"] and b["complete"]
        item=dict(complete=complete,compared_steps=min(len(a["rows"]),len(b["rows"])),
            left_steps=len(a["rows"]),right_steps=len(b["rows"]),
            first_divergence={k:divergence(a["rows"],b["rows"],k) for k in ("action","mode","event_names","event_names_and_values")})
        if complete:
            m,n=a["metrics"],b["metrics"]
            item.update(delta_steps=len(b["rows"])-len(a["rows"]),success_delta=int(n["success"])-int(m["success"]),
                spl_delta=n["spl"]-m["spl"],final_geodesic_delta_m=n["distance_to_goal"]-m["distance_to_goal"])
        pairs[f"{left}_vs_{right}"]=item
    return pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("runs",type=Path,nargs="+")
    a=p.parse_args()
    spec=read_json(a.root/"diagnostics/aa_design_01/sentinels.json")
    uids=[c["uid"] for pair in spec["pairs"] if pair["wave"]==1 for c in pair["cases"]]
    with (a.root/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        index={r["episode_uid"]:r for r in csv.DictReader(f) if r["episode_uid"] in uids}
    with (a.root/"diagnostics/full_opportunities_01/episodes.jsonl").open(encoding="utf-8") as f:
        native={r["episode_uid"]:r for r in map(json.loads,f) if r["episode_uid"] in uids}
    by_uid={uid:{} for uid in uids}
    with gzip.open(a.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt",encoding="utf-8") as f:
        for line in f:
            t=json.loads(line);uid=t["episode_uid"]
            if uid in by_uid:
                r=index[uid]
                hs=hashlib.sha256(bytes(s["action"] for s in t["rows"])).hexdigest()
                if ("H" in by_uid[uid] or int(r["action_print_count"])!=len(t["rows"]) or r["stdout_path"]!=t["stdout_path"]
                        or native[uid]["status"]!="aligned" or native[uid]["actions_sha256"]!=hs):
                    raise ValueError(f"Invalid historical timeline for {uid}")
                by_uid[uid]["H"]=dict(rows=t["rows"],metrics=json.loads(r["metrics_json"]),complete=True,errors=[],path=r["stdout_path"])
    for d in a.runs:
        launch=read_json(d/"launch.json")
        uid,arm=launch["uid"],launch["arm"]
        if uid not in by_uid or arm not in ARMS or arm in by_uid[uid]:
            raise ValueError(f"Duplicate or unspecified identity or arm: {uid} {arm}")
        try:
            run=replay(d,index[uid],native[uid])
        except (OSError,ValueError,KeyError,TypeError,SyntaxError) as ex:
            run=dict(rows=[],metrics=None,complete=False,errors=[f"{type(ex).__name__}: {ex}"],path=str(d))
        by_uid[uid][arm]=run
    report={"complete":True,"episodes":{},"matched_outcomes":{},
        "scope":"Repetitions of an unmodified policy. Outcome changes measure replication variability. "
                "Event values use exact printed scalars. Absence of printed differences cannot prove identical internal states."}
    for uid,recs in by_uid.items():
        if "H" not in recs:
            raise ValueError(f"Missing history for {uid}")
        pair_report=compare(recs)
        missing=[arm for arm in ARMS if arm not in recs]
        report["complete"] &= not missing and all(r["complete"] for r in recs.values())
        trajectories={}
        for arm,r in recs.items():
            rows=r["rows"]
            trajectories[arm]={k:v for k,v in r.items() if k!="rows"}
            trajectories[arm].update(steps=len(rows),actions_sha256=hashlib.sha256(bytes(t["action"] for t in rows)).hexdigest(),
                                     invalidations=invalidations(rows))
        report["episodes"][uid]=dict(trajectories=trajectories,missing_arms=missing,comparisons=pair_report)
    for left,right in COMPARISONS:
        name=f"{left}_vs_{right}"
        contrasts=[e["comparisons"][name] for e in report["episodes"].values()
                   if name in e["comparisons"] and e["comparisons"][name]["complete"]]
        if len(contrasts)==len(uids):
            changes=[c["success_delta"] for c in contrasts]
            report["matched_outcomes"][name]=dict(n=len(changes),fail_to_success=changes.count(1),success_to_fail=changes.count(-1),
                sr_delta_pp=sum(changes)*100/len(changes),mean_spl_delta=sum(c["spl_delta"] for c in contrasts)/len(changes))
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")
    print(json.dumps({"complete":report["complete"],"matched_outcomes":report["matched_outcomes"]}))


if __name__=="__main__":
    main()
