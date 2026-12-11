"""Continue a post-hoc, registered camera intervention through natural STOP/timeout."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from cohort_wave import check_row,read_rows,summarize,locked_plan
from services import ready
from source_pair import digest,save,run_arm


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("uid")
    p.add_argument("out",type=Path)
    p.add_argument("--arms",required=True,nargs="+")
    p.add_argument("--qwen",type=Path,required=True)
    p.add_argument("--vision",type=Path,required=True)
    p.add_argument("--gpu",type=int,required=True)
    a=p.parse_args()
    protocol=json.loads((a.source/"protocol.json").read_text())
    rows=[r for r in protocol["samples"] if r["uid"]==a.uid]
    if len(rows)!=1 or len(set(a.arms))!=len(a.arms):raise ValueError("Invalid choice of registered row or arms")
    row=rows[0]
    split=check_row(row)
    raw=next(r for r in read_rows(a.source/"outcomes.jsonl") if r["row_sha256"]==row["row_sha256"])
    if not raw["acquired"] or any(arm not in raw["branches"] for arm in a.arms):
        raise ValueError("Missing registered camera branch")
    rgb=raw["prefix"][-1]["rgb_sha256"]
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    schedule={arm:raw["branches"][arm]["commands"] for arm in a.arms}
    code=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip()
    locked_plan(a.out/"plan.json",dict(uid=row["uid"],row_sha=row["row_sha256"],source_rgb=rgb,
        schedule=schedule,source_outcomes_sha=digest(a.source/"outcomes.jsonl"),code=code,
        privileged_selection=True,step_budget=500,scope="explanatory trajectory-matched camera intervention selected after visual endpoint audit",
        qwen_snapshot=json.loads((a.qwen/"plan.json").read_text())["ports"]["qwen"]["model"],
        vision={k:v["weight_sha"] for k,v in json.loads((a.vision/"plan.json").read_text())["ports"].items()}))
    # Common lock covers complete native arm. A waiting intervention never takes a second policy GPU.
    gpu_lock=(a.qwen.parent/f".ch4_policy_gpu{a.gpu}.lock").open("a")
    fcntl.flock(gpu_lock,fcntl.LOCK_EX)
    env=json.loads((a.qwen/"ready.json").read_text())["env"]
    os.environ.update(env,OPENAI_API_KEY="local",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      CH4_PAIRED_TRACE="1")
    for arm in a.arms:
        branch=a.out/arm
        branch.mkdir(exist_ok=True)
        completed=list(branch.glob("attempt_*/record.json"))
        if len(completed)>1:raise ValueError("Multiple completed arm records")
        if completed:continue
        if any((v/"released.json").exists() for v in (a.qwen,a.vision)) or not ready(17660,"v1/models"):
            raise RuntimeError("Service lease unavailable")
        locked_plan(branch/"prelude.json",dict(source_rgb=rgb,commands=schedule[arm]))
        os.environ["CH4_INITIAL_FORK"]=str(branch/"prelude.json")
        count=max([int(d.name.split("_")[-1]) for d in branch.glob("attempt_*")] or [0])+1
        attempt=branch/f"attempt_{count:03d}"
        print("RUN",arm,flush=True)
        start=time.monotonic()
        run_arm(attempt,row["scene"],row["row_index"],split,"sham",500,a.gpu)
        rec=summarize(row,attempt,arm,time.monotonic()-start)
        fork=read_rows(attempt/"initial_fork.jsonl")
        actual=[r for r in fork if r["event"]=="prelude_action"]
        returned=read_rows(attempt/"prefix.jsonl")
        if any(returned[r["t"]]["action"]!=r["action"] for r in actual):raise ValueError("Returned policy action mismatch")
        final_frames=[r["rgb"] for r in fork if r["event"]=="post_prelude"]
        rec.update(triggered=any(r["event"]=="trigger" for r in fork),
                   intervention_actions=[r["action"] for r in actual],
                   matched_endpoint=raw["branches"][arm]["rgb_sha256"] in final_frames if schedule[arm] else any(r["event"]=="trigger" for r in fork),
                   privileged_selection=True)
        save(attempt/"record.json",rec)
        print("RESULT",json.dumps(rec),flush=True)
    if not (a.out/"completed.json").exists():save(a.out/"completed.json",dict(arms=a.arms))


if __name__=="__main__":main()
