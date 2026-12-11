"""Refresh the first canonical baseline row in each archived source-version stratum."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import time

from cohort_wave import locked_plan,read_rows
from continue_fit import lease_running
from source_pair import digest,PYTHON,save


def active_lease(root,first,kind):
    choices=[root/first,*sorted(p for p in root.glob(f"renew_{kind}_*") if p.is_dir())]
    return next((p for p in reversed(choices) if lease_running(p,kind)),None)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("cohorts",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    root=a.root
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/"manager.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cohort=a.cohorts/"historical_discovery.jsonl"
    rows=read_rows(cohort)
    choice={}
    for i,r in enumerate(rows):
        hist=r["historical_provenance"]
        choice.setdefault((hist["source_group"],hist["policy_sha256"]),dict(offset=i,uid=r["uid"],
                   group=hist["source_group"],historical_policy_sha=hist["policy_sha256"]))
    specs=list(choice.values())
    here=Path(__file__).resolve().parent
    code=subprocess.check_output(["git","-C",str(here),"rev-parse","HEAD"],text=True).strip()
    locked_plan(a.out/"plan.json",dict(cohort_sha256=digest(cohort),selection="first registered row per historical provenance",
                code=code,selection_rows=specs,arm="baseline",step_budget=500))
    for item in specs:
        out=a.out/f'row_{item["offset"]:04d}'
        while not (out/"completed.json").is_file():
            q=active_lease(root,"qwen04","qwen")
            v=active_lease(root,"vision03","vision")
            if not q or not v:
                time.sleep(30)
                continue
            log=a.out/f'row_{item["offset"]}_{time.time_ns()}.log'
            cmd=[PYTHON,"-u",str(here/"cohort_wave.py"),str(a.cohorts),"historical_discovery",str(out),
                 "--qwen",str(q),"--vision",str(v),"--offset",str(item["offset"]),"--count","1",
                 "--gpu","3","--arms","baseline"]
            with log.open("xb") as stream:
                p=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,CH4_RENDER_PHYSICAL_GPU="2"))
            if p.returncode and lease_running(q,"qwen") and lease_running(v,"vision"):
                raise RuntimeError(f"Unexpected evaluator failure; inspect {log}")
        print("COMPLETED_REFERENCE",item["uid"],flush=True)
    if not (a.out/"completed.json").exists():save(a.out/"completed.json",dict(completed=len(specs)))


if __name__=="__main__":main()
