"""Validate the same-decision A/A against the uninterrupted dispatcher and its independently selected historical source."""
import argparse
import json
from pathlib import Path

from build_episode_index import checksum


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def diff(a,b):
    return sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))


def check(value,reason):
    if not value:
        raise ValueError(reason)


def report(root,exp):
    a=exp/"arm";old=root/"experiments/blacklist_closed_loop_20261203_01/arms/ep83_control"
    uid="bxsVRursffK:83"
    sel=read(a/"selected.json");ref_sel=read(old/"selected.json")
    ids=("uid","episode_sha256","start_position","start_rotation","legal_views_by_instance_sha256","dataset_sha256","config_block_sha256","global_index")
    check(sel["uid"]==uid and all(sel[k]==ref_sel[k] for k in ids),"Different source identities")
    raw=read(a/"decision_restores.json"); end=read(a/"diagnostic_end.json")
    launch=read(exp/"plan.json"); exit_=read(exp/"exit.json")
    check(exit_["status"]=="complete" and exit_["termination"]==end and exit_["owned_services_exited"],"Incomplete batch")
    check(raw["uid"]==uid and end["gate"]==raw["t"] and end["prior_actions"]==end["next_decision"]==raw["t"]+1,"Missing executed decision")
    gate=lines(a/"gate.jsonl")
    check(sum(r.get("release",False) for r in gate)==0 and gate[-1]["release_count"]==0,"Unexpected intervention")
    onset,=[r for r in gate if r.get("first_eligible")]
    action,=[r for r in gate if r["kind"]=="gate_action" and r["t"]==onset["t"]]
    check(onset["t"]==raw["t"] and (action["action"],action["mode"])==(raw["reference"]["action"],raw["reference"]["mode"]),"Wrong decision")
    fresh=lines(a/"observer.jsonl")[1:]; hist=lines(old/"observer.jsonl")[1:]
    check(len(fresh)==end["prior_actions"] and [r["t"] for r in fresh]==list(range(len(fresh))),"Discontinuous observer")
    diffs=[r["t"] for r,h in zip(fresh,hist) if (r["mode"],r["action"])!=(h["mode"],h["action"])]
    current=lines(a/"prefix.jsonl");arch=lines(old/"prefix.jsonl")
    policy_inputs=[(x["t"],x["groups"]["input/observations"]) for x in current if x["phase"]=="begin"]
    historic_inputs={x["t"]:x["groups"]["input/observations"] for x in arch if x["phase"]=="begin"}
    check(len(policy_inputs)==len(fresh),"Missing full input coverage")
    copies=[]
    for i,v in enumerate(raw["copies"],1):
        p=diff(raw["reference_pre"],v["pre"]);q=diff(raw["reference_post"],v["post"])
        check(v["copy"]==i and p==v["pre_differences"] and q==v["post_differences"],"Stored mismatch groups incorrect")
        same_output=v["control_output"]==raw["reference"]
        check(same_output==v["control_matches_uninterrupted"],"Wrong output match")
        copies.append(dict(copy=i,before_diff=p,after_diff=q,control_matches_uninterrupted=same_output))
    check(len(copies)==2,"Expected two independent restores in the same worker")
    strict=all(not c["before_diff"] and not c["after_diff"] and c["control_matches_uninterrupted"] for c in copies)
    strict=strict and not raw["capture_gaps"] and not raw["reference_resume_differences"]
    check(strict==raw["all_equal"],"Full replay status mismatch")
    files=(a/"decision_restores.json",a/"diagnostic_end.json",a/"observer.jsonl",a/"gate.jsonl",a/"prefix.jsonl",
           a/"response_matches.jsonl",a/"selected.json",a/"restore_launch.json",a/"worker.log",exp/"plan.json",exp/"exit.json")
    first=next(x for x in current if x["phase"]=="branch")
    historic_gate=next(x for x in arch if x["phase"]=="branch")
    return dict(uid=uid,gate=raw["t"],source_commit=launch["harness_commit"],original_decision=raw["reference"],
        states_compared_pre=len(raw["reference_pre"]),states_compared_post=len(raw["reference_post"]),
        copies=copies,copy_to_copy_post_differences=diff(raw["copies"][0]["post"],raw["copies"][1]["post"]),
        reference_after_resume_diff=raw["reference_resume_differences"],capture_gaps=raw["capture_gaps"],strict_all_equal=strict,
        compared_prior_random_draws=raw["prior_cupy_draws"],decision_draws=raw["native_cupy_draws_in_decision"],
        history=dict(reference=str(old),prior_action_mode_frames=len(fresh),differences=diffs,
                     prior_input_frames=len(policy_inputs),input_differences=[t for t,h in policy_inputs if historic_inputs.get(t)!=h],
                     previous_run_gate_diff=diff(first["groups"],historic_gate["groups"]) if first["t"]==historic_gate["t"] else None),
        after_execution=end,budget=dict(seconds=exit_["finish"]-launch["start"],kib=exit_["output_kib"],
            gpu=launch["gpu"],owned_services_exited=exit_["owned_services_exited"]),
        evidence={str(p.relative_to(root)):checksum(p) for p in files},exp_directory=str(exp),
        warning="One original post-perception decision under a shared resident map and weights. Restored at the first eligible gate before dispatch. Each replay is compared to the actual uninterrupted original call. No multi-step closed-loop restoration or intervention outcome was tested.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("experiment",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();data=report(args.root.resolve(),args.experiment.resolve())
    with args.out.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")
    print(json.dumps({k:data[k] for k in ("gate","copies","strict_all_equal","budget")}))

