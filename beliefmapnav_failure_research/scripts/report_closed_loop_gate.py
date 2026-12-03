"""Validate two freshly executed arms and report measured outcomes separately from historical variability."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

from build_episode_index import checksum, close_yaw, heading, results
from compare_aa_sentinels import observer_report, read_json, read_stdout


ACCEPT = {"matched_gate", "matched_zero_trigger"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def parse_gate(path, arm, uid, policy, rows):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    check(len(records) >= 2, "Incomplete gate stream")
    header, close = records[0], records[-1]
    check(tuple(header.get(k) for k in ("kind", "schema", "uid", "arm", "policy_sha256"))
          == ("header", 1, uid, arm, policy), "Gate header differs from launch")
    fingerprints = {k:header[k] for k in ("observer_sha256","rule_sha256","hook_sha256","prefix_module_sha256")}
    check(all(re.fullmatch("[a-f0-9]{64}",h) for h in fingerprints.values()), "Invalid harness fingerprint")
    check(close["kind"] == "close" and close["completed"] is True and close["steps"] == len(rows),
          "Gate stream lacks a complete matching footer")
    hits, outcomes, actions = {}, {}, {}
    seen_t = -1
    for event in records[1:-1]:
        t, kind = event["t"], event["kind"]
        check(type(t) is int and seen_t <= t < len(rows), "Gate event outside ordered decisions")
        seen_t = t
        if kind == "insert":
            continue
        if kind == "spatial_gate":
            check(t not in hits and all(type(event.get(k)) is bool for k in ("qualifies", "release", "first_eligible")),
                  "Duplicate or malformed spatial hit")
            check(event["prior_actions_sha256"] == actions_digest(rows[:t]), "Gate action history differs from stdout")
            hits[t] = event
        elif kind == "gate_outcome":
            check(t in hits and t not in outcomes, "Unlinked gate outcome")
            outcomes[t] = event
        elif kind == "gate_action":
            check(t in outcomes and t not in actions and (event["action"], event["mode"]) ==
                  (rows[t]["action"], rows[t]["mode"]), "Gate action differs from stdout")
            actions[t] = event
        else:
            raise ValueError(f"Unknown gate event kind {kind}")
    check(hits.keys() == outcomes.keys() == actions.keys(), "Incomplete spatial hit")
    first = next((t for t,e in hits.items() if e["qualifies"]), None)
    releases = [t for t,e in hits.items() if e["release"]]
    check([t for t,e in hits.items() if e["first_eligible"]] == ([] if first is None else [first]),
          "Gate first-eligible marker differs from hit stream")
    expected = [first] if arm == "treatment" and first is not None else []
    check(releases == expected, "Pulse must occur exactly once on first eligible treatment hit")
    check((close["first_eligible_step"],close["release_count"],close["spatial_hits"]) ==
          (first,len(releases),len(hits)), "Gate counters disagree with events")
    branch = None if first is None else {"pre":hits[first],"post":outcomes[first],"issued":actions[first]}
    return {"first":first,"hit_count":len(hits),"release_count":len(releases),"branch":branch,
            "sha256":checksum(path),"source_sha256":fingerprints}


def qwen_calls(path, arm, uid):
    samples = []
    occurrences, totals = Counter(), Counter()
    post = False
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads,stream):
            request = row["request_sha256"]
            check(re.fullmatch("[0-9a-f]{64}",request) and row["uid"] == uid and
                  row["occurrence"] == occurrences[request], "Qwen request identity or occurrence mismatch")
            key = f"{uid}/100/{request}/{occurrences[request]}"
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],"big") >> 1
            check(seed == row["seed"] and type(row["pre_branch"]) is bool, "Qwen seed or timing mismatch")
            occurrences[request] += 1
            pre, source = row["pre_branch"], row["source"]
            check(not (pre and post), "Qwen request returned to the pre-gate phase")
            check(source == "local_qwen" or (arm == "treatment" and pre and source == "identical_prebranch_request"),
                  "Unknown Qwen response origin")
            post |= not pre
            totals[source] += 1
            if pre:
                response = json.dumps(row["response"],sort_keys=True,ensure_ascii=False,allow_nan=False,
                                      separators=(",",":")).encode()
                samples.append((request,row["occurrence"],seed,hashlib.sha256(response).hexdigest()))
    return {"prefix":samples,"counts":dict(totals),"sha256":checksum(path)}


def validate_arm(directory, uid, arm, master, native):
    launch, sel, end, valid = [read_json(directory / f"{k}.json") for k in ("launch","selected","exit","validated")]
    check((launch["uid"],launch["arm"],launch["run_requested"],launch["policy_sha256"]) ==
          (uid,arm,True,master["policy_sha256"]), "Launch identity or deployment source mismatch")
    check((sel["uid"],str(sel["episode_id"]),Path(sel["scene_id"]).name.split(".")[0],sel["category"],
           sel["global_index"],sel["episode_sha256"],sel["seed"]) ==
          (uid,master["episode_id"],master["scene_id"],master["target_category"],int(master["global_index"]),
           master["dataset_row_sha256"],100), "Selected Habitat episode mismatch")
    check(sel["start_position"] == json.loads(master["start_position_json"]) and
          sel["start_rotation"] == json.loads(master["start_rotation_json"]) and
          (sel["dataset_sha256"],sel["config_block_sha256"],sel["goals_key"]) ==
          (native["dataset_sha256"],native["config_sha256"],native["goals_key"]), "Start, configuration or goals mismatch")
    check(end["returncode"] == 0 and math.isfinite(end["elapsed_seconds"]) and end["elapsed_seconds"] > 0,
          "Incomplete worker exit or elapsed time")
    rows, stats, failed = read_stdout(directory/"stdout.log")
    finals = results(directory/"final_result.txt")
    check(len(finals) == 1 and stats == [finals[0]["metrics"]], "Terminal metrics disagree across files")
    final = finals[0]
    metrics = final["metrics"]
    expected_failures = [] if final["success"] else [(master["episode_id"],master["scene_id"],final["failure_reason"])]
    check(failed == expected_failures and close_yaw(metrics["start_yaw"],heading(sel["start_rotation"])),
          "Failure identity or initial yaw mismatch")
    i = int(master["global_index"])
    check(valid["uid"] == uid and valid["steps"] == len(rows) and 0 < len(rows) <= 500 and
          valid["success"] == final["success"] and valid["failure_reason"] == final["failure_reason"] and
          valid["stdout_sha256"] == checksum(directory/"stdout.log") and
          valid["splits"] == {"start_split":[i],"end_split":[i+1],"last_episodes":[0]}, "Validated result mismatch")
    rich = observer_report(directory/"observer.jsonl",uid,launch["policy_sha256"],rows)
    check(rich["valid"], f"Observer failed: {rich['errors'][:2]}")
    with (directory/"prefix.jsonl").open(encoding="utf-8") as stream:
        prefix_header = json.loads(next(stream,"null"))
    check(isinstance(prefix_header,dict) and prefix_header.get("phase") == "header" and
          prefix_header.get("uid") == uid and prefix_header.get("schema") == 1, "Prefix header or UID mismatch")
    calls = Counter()
    with (directory/"observer.jsonl").open(encoding="utf-8") as stream:
        next(stream)
        for step in map(json.loads,stream):
            calls.update("detector_return_"+e["model"] for e in step.get("detectors",[]))
            calls.update(e["kind"] for e in step["events"] if e["kind"] in ("mask","vqa","pointnav","blacklist_hit"))
    gate = parse_gate(directory/"gate.jsonl",arm,uid,launch["policy_sha256"],rows)
    fingerprints = gate["source_sha256"]
    source = launch["paired_source_sha256"]
    check((launch["observer_sha256"],source["closed_loop_gate.py"],source["audit_aa_blacklist_gate.py"],
           source["closed_loop_prefix.py"]) == tuple(fingerprints[k] for k in
           ("observer_sha256","hook_sha256","rule_sha256","prefix_module_sha256")), "Live gate differs from launch manifest")
    check(launch["paired_seeds"] == {"CUPY_SEED":"100","PYTHONHASHSEED":"100"}, "Pair seed controls missing")
    qwen = qwen_calls(directory/"qwen_draws.jsonl",arm,uid)
    calls.update({"qwen_"+k:v for k,v in qwen["counts"].items()})
    outcome = {k:metrics[k] for k in ("success","spl","distance_to_goal")}
    outcome.update(steps=len(rows), path_m=None, elapsed_s=end["elapsed_seconds"], failure_reason=final["failure_reason"])
    return {"dir":directory,"selection":sel,"rows":rows,"metrics":metrics,"gate":gate,"outcome":outcome,
            "qwen":qwen,"paired_source_sha256":source,
            "gpu":launch.get("physical_gpu"), "observed_calls":dict(calls),
            "files_sha256":{"stdout":valid["stdout_sha256"],"observer":rich["sha256"],
                "prefix":checksum(directory/"prefix.jsonl"),"qwen":qwen["sha256"],"gate":gate["sha256"],"launch":checksum(directory/"launch.json"),
                "selected":checksum(directory/"selected.json")}}


def add_geometry(record, master, native, historical_sim):
    origin = Path(record["selection"]["package_origins"]["habitat_sim"]).resolve()
    check(origin == historical_sim and origin.is_file(), "Fresh arm simulator differs from the audited native replay")
    sys.path.insert(0, str(origin.parent.parent))
    import habitat_sim as hs
    from replay_full_opportunities import EngineCache, replay
    from verify_full_opportunities import path_efficiency
    check(Path(hs.__file__).resolve() == origin and hs.__version__.split("+")[0] == "0.2.5",
          "Unexpected Habitat-Sim version or import origin")
    geo = {"success":int(record["metrics"]["success"])}
    steps = [(r["mode"],r["action"],r["action_line"]) for r in record["rows"]]
    engines = EngineCache(hs)
    try:
        replay(hs,engines,dict(master,metrics_json=json.dumps(record["metrics"])),steps,geo,1e-4)
    finally:
        engines.close()
    check(geo["status"] == "aligned" and geo["dataset_sha256"] == native["dataset_sha256"] and
          geo["config_sha256"] == native["config_sha256"], "Navigation replay disagrees with endpoint or configuration")
    path_m = geo["replay_path_length_m"]
    spl = path_efficiency(geo["replay_start_distance_m"],geo["replay_post_m"],path_m,geo["success"])["spl"]
    check(abs(spl-record["metrics"]["spl"]) < 1e-5, "Measured route disagrees with SPL")
    record["outcome"]["path_m"] = path_m


def actions_digest(rows):
    return hashlib.sha256(bytes(r["action"] for r in rows)).hexdigest()


def match_pair(control, treatment, prefix):
    a, b = control["gate"], treatment["gate"]
    check(a["source_sha256"] == b["source_sha256"], "Different observer or intervention implementation between arms")
    check(control["paired_source_sha256"] == treatment["paired_source_sha256"], "Different launch harnesses")
    if prefix["status"] not in ("matched_branch_prefix","matched_no_trigger"):
        return ("prefix_mismatch" if prefix["status"] == "prefix_diverged" else "invalid_or_partial"), None
    if control["qwen"]["prefix"] != treatment["qwen"]["prefix"]:
        return "prefix_mismatch", {"difference":"pre-branch Qwen requests or responses"}
    check(treatment["qwen"]["counts"].get("identical_prebranch_request",0) == len(treatment["qwen"]["prefix"]),
          "Equal pre-gate Qwen requests did not use the paired response")
    t = a["first"]
    check(t == b["first"] == prefix["branch_t"], "First eligible decisions differ from matched prefix")
    end = len(control["rows"]) if t is None else t
    check(prefix["matched_decisions"] == end, "Incomplete coverage of pre-treatment decisions")
    pairs = zip(control["rows"][:end],treatment["rows"][:end])
    check(len(treatment["rows"]) >= end and all((p["action"],p["mode"]) == (q["action"],q["mode"]) for p,q in pairs),
          "Actions or modes differ before pulse")
    if t is None:
        check(prefix["status"] == "matched_no_trigger" and len(control["rows"]) == len(treatment["rows"]) and
              control["metrics"] == treatment["metrics"], "Zero-trigger trajectories have different endpoints")
        return "matched_zero_trigger", None
    check(prefix["status"] == "matched_branch_prefix","Prefix does not authenticate the branch")
    left, right = a["branch"], b["branch"]
    left_pre = {k:v for k,v in left["pre"].items() if k not in ("arm","release")}
    right_pre = {k:v for k,v in right["pre"].items() if k not in ("arm","release")}
    check(left_pre == right_pre,"Pre-gate evidence differs between paired arms")
    check(left["pre"]["release"] is False and right["pre"]["release"] is True, "Pulse treatment contrast missing")
    check(left["post"]["map_reset"] is True and left["post"]["goal_after_gate"] is None, "Native rejection not observed")
    return "matched_gate", {"t":t,"control":left,"treatment":right,
                          "treatment_retained_goal":right["post"]["goal_after_gate"] is not None,
                          "issued_action_changed":left["issued"]["action"]!=right["issued"]["action"]}


def historical(root, wanted):
    with (root/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        master = {r["episode_uid"]:r for r in csv.DictReader(f) if r["episode_uid"] in wanted}
    with (root/"diagnostics/full_opportunities_01/episodes.jsonl").open(encoding="utf-8") as f:
        native = {r["episode_uid"]:r for r in map(json.loads,f) if r["episode_uid"] in wanted}
    check(master.keys() == native.keys() == wanted and all(r["status"]=="aligned" for r in native.values()),
          "Historical identity or geometry is missing")
    return master, native


def describe(arm, historical_digest):
    return {"directory":str(arm["dir"]), "outcome":arm["outcome"], "gpu":arm["gpu"], "files_sha256":arm["files_sha256"],
            "actions_sha256":actions_digest(arm["rows"]), "same_historical_actions":actions_digest(arm["rows"]) == historical_digest,
            "observed_calls":arm["observed_calls"], "gate":arm["gate"]}


def incomplete(directory):
    summary = {"directory":str(directory),"validated":False}
    try:
        if (directory/"exit.json").is_file():
            summary["worker_exit"] = read_json(directory/"exit.json")
        if (directory/"stdout.log").is_file():
            rows,stats,_ = read_stdout(directory/"stdout.log")
            summary.update(issued_steps=len(rows),actions_sha256=actions_digest(rows),terminal_metrics_observed=len(stats))
    except (OSError,ValueError,KeyError,TypeError,SyntaxError) as exc:
        summary["read_error"] = str(exc)
    return summary


def evaluate(uid, directories, master, native, simulator):
    old = json.loads(master["metrics_json"])
    result = {"episode_uid":uid, "status":"invalid_or_partial", "arms":{}, "errors":[],
              "history":{"success":int(old["success"]),"spl":old["spl"],"steps":int(master["action_print_count"]),
                         "distance_to_goal":old["distance_to_goal"],"path_m":native["replay_path_length_m"],
                         "actions_sha256":native["actions_sha256"]}}
    arms = {}
    for key, directory in zip(("control","treatment"),directories):
        try:
            record = validate_arm(directory,uid,key,master,native)
            result["arms"][key] = describe(record,native["actions_sha256"])
            if simulator:
                add_geometry(record,master,native,simulator)
            arms[key] = record
        except (OSError,ValueError,TypeError,IndexError,KeyError,RuntimeError,ImportError,SyntaxError) as exc:
            result["errors"].append(f"{key}: {type(exc).__name__}: {exc}")
            if key not in result["arms"]:
                result["arms"][key] = incomplete(directory)
    if len(arms)!=2:
        return result
    try:
        from closed_loop_prefix import compare_files
        control, treatment = arms["control"], arms["treatment"]
        fields = ("legal_views_by_instance_sha256","goal_instances","legal_viewpoints","start_position","start_rotation","seed")
        check(all(control["selection"][k] == treatment["selection"][k] for k in fields), "Selected start or goal set differs across arms")
        prefix = compare_files(control["dir"]/"prefix.jsonl",treatment["dir"]/"prefix.jsonl")
        result["prefix"] = prefix
        status, branch = match_pair(control,treatment,prefix)
        result.update(status=status, branch=branch)
        if status == "matched_gate":
            a,b = control["outcome"],treatment["outcome"]
            delta = {k:b[k]-a[k] for k in ("success","spl","steps","distance_to_goal","elapsed_s")}
            delta["path_m"] = b["path_m"]-a["path_m"] if simulator else None
            result["paired_difference"] = delta
            call_a,call_b = control["observed_calls"],treatment["observed_calls"]
            result["observed_call_differences"] = {k:call_b.get(k,0)-call_a.get(k,0) for k in sorted(call_a.keys()|call_b.keys())}
    except (OSError,ValueError,TypeError,IndexError,KeyError,RuntimeError,ImportError) as exc:
        result["errors"].append(f"pair: {type(exc).__name__}: {exc}")
        result["status"] = "invalid_or_partial"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--pair",nargs=3,action="append",metavar=("UID","CONTROL","TREATMENT"),required=True)
    parser.add_argument("--skip-geometry",action="store_true",help="Quick structural check. Distances travelled remain null.")
    parser.add_argument("--plan",type=Path,help="Optional supervisor plan with fixed budget_start and wall_limit_seconds")
    args = parser.parse_args()
    wanted = {spec[0] for spec in args.pair}
    if len(wanted)!=len(args.pair):
        parser.error("Duplicate UID")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    masters,natives = historical(args.root,wanted)
    simulator = None
    if not args.skip_geometry:
        geometry_metadata = read_json(args.root/"diagnostics/full_opportunities_01/run.json")
        simulator = Path(geometry_metadata["habitat_sim_path"]).resolve()
    pairs = [evaluate(uid,(Path(a),Path(b)),masters[uid],natives[uid],simulator) for uid,a,b in args.pair]
    passed = all(p["status"] in ACCEPT for p in pairs)
    worker_s = sum(arm["outcome"]["elapsed_s"] for p in pairs for arm in p["arms"].values() if "outcome" in arm)
    resources = {"validated_worker_seconds":worker_s, "geometry":"skipped" if args.skip_geometry else "cpu_native_replay"}
    if args.plan:
        plan = read_json(args.plan)
        resources.update(plan_sha256=checksum(args.plan), budget_start=plan["budget_start"],
                         wall_limit_seconds=plan["wall_limit_seconds"],report_unix=time.time())
        resources["deadline_at_report"] = resources["report_unix"] >= resources["budget_start"] + resources["wall_limit_seconds"]
    cells = Counter()
    for pair in pairs:
        if pair["status"] == "matched_gate":
            a = int(pair["arms"]["control"]["outcome"]["success"])
            b = int(pair["arms"]["treatment"]["outcome"]["success"])
            cells[f"{a}_to_{b}"] += 1
    out = {"continue_batch":passed,"episodes":pairs,"resources":resources,
           "pulse_arm_counts":{f"{a}_to_{b}":cells[f"{a}_to_{b}"] for a in (0,1) for b in (0,1)},
           "status_counts":dict(Counter(p["status"] for p in pairs)),
           "scope":"Historical outcomes describe replication variation. Each paired difference compares fresh control and treatment "
                   "only after matching the recorded pre-gate prefix. A single stochastic continuation per arm cannot isolate "
                   "post-gate random variation or estimate population efficacy."}
    if resources.get("deadline_at_report"):
        out["continue_batch"] = False
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(out,f,indent=2,allow_nan=False,ensure_ascii=False)
        f.write("\n")
    print(json.dumps({"continue_batch":out["continue_batch"],"statuses":[p["status"] for p in pairs]}))
    return 0 if out["continue_batch"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
