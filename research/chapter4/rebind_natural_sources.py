"""Retain the primary natural cohort; rebind only failed source-distance checks using native query order."""
import argparse
import csv
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import time

from natural_query_transfer import common,replay
from lock_query_motion import MODEL
from source_pair import ROOT,digest,save


def read(p):
    return json.loads(p.read_text())


def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    guard=(a.out/"worker.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=read(a.original/"plan.json")
    if digest(a.model)!=plan["model"] or plan["model"]!=MODEL:raise ValueError("Frozen model differs")
    design=dict(plan,original_plan_sha=digest(a.original/"plan.json"),amendment_code=digest(Path(__file__)),
        correction="After an actual source-distance disagreement, CPU-only comparison showed that the same agent XYZ produced a different multi-goal distance when queried after the end vs in the original step order. Preserve the primary record. Re-render only sources rejected for that one check and only when the chronological CPU value matches the archival source. Reuse exact freezes without any model change.")
    if not (a.out/"plan.json").exists():save(a.out/"plan.json",design)
    if read(a.out/"plan.json")!=design:raise ValueError("Rebinding protocol changed")
    models=read(a.model)["models"]
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        meta={q["episode_uid"]:q for q in csv.DictReader(f)}
    uids=set(plan["ids"])
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seq={q["episode_uid"]:q["rows"] for q in map(json.loads,f) if q["episode_uid"] in uids}
    modules=common(a)
    modified=[]
    for i,uid in enumerate(plan["ids"]):
        name=f"{i:03d}_{uid.replace(':','_')}.json"
        raw=a.original/name
        while not raw.exists():time.sleep(4)
        row=read(raw);out=a.out/name
        folder=a.out/uid.replace(":","_")
        orig=a.original/uid.replace(":","_")
        if out.exists():
            if not out.is_symlink() and read(out)["original_sha"]!=digest(raw):raise ValueError("Changed source")
            if not out.is_symlink():modified.append(uid)
            continue
        eligible=row["status"]=="unbound_source_geodesic"
        if eligible:
            findings=a.audit/name
            while not findings.exists():time.sleep(4)
            details=read(findings)
            if details["source_sha"]!=digest(raw):raise ValueError("Failed-distance audit did not match")
            eligible=(details["logged"] is not None and details["all_steps"] is not None and
                      abs(details["logged"]-details["all_steps"])<=.01)
        if not eligible:
            if not folder.exists():folder.symlink_to(orig)
            out.symlink_to(raw);continue
        folder.mkdir(parents=True,exist_ok=True)
        frozen=orig/"frozen.json"
        if digest(frozen)!=row["frozen_sha"]:raise ValueError("Missing original blinded decision")
        if not (folder/"frozen.json").exists():shutil.copy2(frozen,folder/"frozen.json")
        while True:
            if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                time.sleep(5);continue
            with a.renderer_lock.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                fixed=replay(meta[uid],seq[uid],models,a,modules,folder,sequential_metrics=True)
            break
        if fixed.get("frozen_sha")!=row["frozen_sha"] or fixed.get("choices")!=row.get("choices"):
            raise ValueError("Corrected source selection differs")
        save(out,dict(fixed,original_sha=digest(raw),distance_audit_sha=digest(findings)))
        modified.append(uid)
        print(uid,row["status"],fixed["status"],flush=True)
    save(a.out/"complete.json",dict(n=len(uids),replayed=modified,original_plan=digest(a.original/"plan.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("model","original","audit","library","renderer_lock","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
