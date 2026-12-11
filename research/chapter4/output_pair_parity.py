"""Audit each step of a completed shadow-output pair and report the first disagreement per field."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def differences(one,two):
    fields=set(one)|set(two)
    return sorted(k for k in fields if k!="elapsed_s" and (k not in one or k not in two or one[k]!=two[k]))


def compare(native,compact):
    gates={}
    first={}
    a,b=native["trace"],compact["trace"]
    keys=("identity","steps","action_sha256","action_mode_sha256","actions","metrics","truncated_protocol")
    for key in keys:
        gates[key]=key in native["outcome"] and key in compact["outcome"] and native["outcome"][key]==compact["outcome"][key]
    asteps,bsteps=a["records"],b["records"]
    gates["trace_coverage"]=len(asteps)==len(bsteps)==native["outcome"]["steps"] and bool(asteps)
    for step,(left,right) in enumerate(zip(asteps,bsteps)):
        for key in differences(left,right):
            first.setdefault(key, dict(step_ordinal=step,native=left.get(key),compact=right.get(key)))
    gates["state"]=not first
    gates["requests_and_responses"]=a["reviews"]==b["reviews"]
    gates["same_process_configuration"]=native["configuration"]==compact["configuration"]
    gates["same_selected_dataset_episode"]=native["identity"]==compact["identity"]
    costs={}
    for label,arm in (("native",native),("compact",compact)):
        records=arm["trace"]["records"]
        costs[label]=dict(review_calls=len(arm["trace"]["reviews"]),runtime_s=arm["outcome"]["elapsed_s"],
                          policy_info_s=sum(row["elapsed_s"] for row in records),jpeg_bytes=arm["jpeg_bytes"],jpegs=arm["jpeg_count"],
                          diagnostic_states=len(records),frontier_nonempty_steps=sum(bool(row.get("frontier_gains")) for row in records))
    gates["numbered_collages_suppressed"]=costs["compact"]["jpegs"]==0 and costs["native"]["jpegs"]>0
    return dict(accepted=all(gates.values()),gates=gates,first_step_difference=first,costs=costs,
                skipped_review_coverage=not bool(a["reviews"]),changed_fields=sorted(first))


def run(pair,out):
    arms=[]
    for mode in ("native","compact"):
        base=pair/mode
        files=[f for f in (base/"merge_images").glob("*/*.jpg") if f.stem.isdigit()]
        launch=read(base/"launch.json")
        identity=read(base/"identity.json")
        configuration={k:launch[k] for k in ("commit","gpu","render_gpu","arm","step_budget","source_manifest","runtime","ports","policy_sha256")}
        origin={k:identity[k] for k in ("split","scene","row_index","raw_episode_id","category","start_position","start_rotation",
                                        "episode_sha256","goal_views_sha","split_root_sha256")}
        origin["selected_live"]=read(base/"selected_live.json")
        arms.append(dict(outcome=read(base/"outcome.json"),trace=read(base/"output_trace.json"),
                         jpeg_count=len(files),jpeg_bytes=sum(f.stat().st_size for f in files),configuration=configuration,identity=origin))
    report=compare(*arms)
    # Both arms use the same acquired lease; keep its hash distinct from per-step response comparison.
    report["service_generation_sha256"]=hashlib.sha256((pair/"service_generation.json").read_bytes()).hexdigest()
    report["pair"]=str(pair)
    with out.open("x",encoding="utf8") as f:
        json.dump(report,f,allow_nan=False,indent=2)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();print(json.dumps(run(a.pair,a.out),indent=2))
