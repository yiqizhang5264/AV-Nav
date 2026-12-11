"""Summarize the canonical schedule and compare any completed original-output references with compact replicas."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

from resume_episode import atomic_json,file_hash


def read(p):return json.loads(p.read_bytes())


def stream_signature(path,drop):
    h=hashlib.sha256();n=0
    for line in path.read_bytes().splitlines():
        row=json.loads(line)
        for k in drop:row.pop(k,None)
        h.update(json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n");n+=1
    return dict(n=n,sha=h.hexdigest())


def native_refs(root,plan):
    results=[]
    for ref in plan["reference_audit"]:
        label=ref["offset"];old=Path("/home/zyq/AV-Nav/runs/ch4_live_20261211_a/canonical_reference01")/("row_%04d"%label)
        traces=sorted(old.glob("*/attempt_*/outcome.json"))
        slot=root/"slots"/("%04d"%label)
        compact=(slot/"canonical_completed.json").is_file()
        rec=dict(offset=label,uid=ref["uid"],native_available=bool(traces),compact_available=compact,
                 strict_reuse=False,reason="Output modes differ; retained as a separate natural comparator")
        if compact and traces:
            b=read(slot/"canonical_completed.json");bf=slot/b["attempt"];af=traces[-1].parent
            result_a=read(af/"outcome.json");result_b=read(bf/"outcome.json")
            launch_a=read(af/"launch.json");launch_b=read(bf/"launch.json")
            rec.update(exact_identity=read(af/"identity.json")==read(bf/"identity.json"),source_configs={
                k:launch_a[k]==launch_b[k] for k in ("commit","gpu","render_gpu","arm","step_budget","runtime","policy_sha256","ports","source_manifest")},
                prefix_equal=stream_signature(af/"prefix.jsonl",["elapsed_s"])==stream_signature(bf/"prefix.jsonl",["elapsed_s"]),
                draws_equal=stream_signature(af/"draws.jsonl",["elapsed_s"])==stream_signature(bf/"draws.jsonl",["elapsed_s"]),
                outcome_equal={k:result_a[k]==result_b[k] for k in ("metrics","action_mode_sha256","action_sha256","steps")},
                native=str(af),compact=str(bf))
        results.append(rec)
    return results


def status(root):
    plan=read(root/"registry.json")
    slots=root/"slots";finals=list(slots.glob("*/canonical_completed.json"));counts=Counter()
    for f in finals:
        result=read(f);counts["steps"]+=result["steps"];counts["draws"]+=result["draws"]
    gates={}
    first=Path("/home/zyq/AV-Nav/runs/ch4_baseline_output_20261212_a/fit32_pair_b/comparison.json")
    gates["compact32"]={"report_present":first.is_file()}
    p=root/"canonical_gate/comparison.json"
    gates["canonical56"]=read(p) if p.is_file() else dict(report_present=False,started_modes=[p.name for p in (root/"canonical_gate").glob("*_attempt_*") if p.is_dir()])
    events=root/"supervisor.jsonl";recent=[json.loads(v) for v in events.read_bytes().splitlines()[-2:]] if events.is_file() else []
    return dict(epoch=time.time(),registry_sha=file_hash(root/"registry.json"),queue_sha=plan["queue_sha"],registered=plan["count"],
                gate_status=gates,canonical_completed=len(finals),native_receipts=len(list(slots.glob("*/completed.json"))),
                native_attempt_directories=sum(f.is_dir() for f in slots.glob("*/attempt_*")),counts=counts,
                reference_comparison=native_refs(root,plan),recent=recent)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--watch",action="store_true");a=p.parse_args()
    while True:
        report=status(a.root);atomic_json(a.root/"progress.json",report)
        if not a.watch or report["canonical_completed"]==report["registered"]:break
        time.sleep(60)
