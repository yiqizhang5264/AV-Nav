"""Run fixed training offsets and actual native counterpart, yielding GPU between episodes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from cohort_wave import one, check_row, locked_plan, read_rows
from service_generation import resolve_service, immutable_hash
from source_pair import digest, save


def run(cohorts, out, live):
    q, v = live/"qwen04", live/"vision03"
    src = cohorts/"fit.jsonl"
    reg = json.loads((cohorts/"register.json").read_text())
    if reg["queues"]["fit"]["file_sha256"] != digest(src):
        raise ValueError("Fit cohort changed")
    rows = read_rows(src)
    samples = [rows[i] for i in (0,4,8)]
    arms = ["write_attested", "write_shadow", "baseline"]
    out.mkdir(parents=True, exist_ok=True)
    code = subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"], text=True).strip()
    locked_plan(out/"protocol.json",dict(code=code, source=digest(src), services=immutable_hash([q,v]),
        offsets=[0,4,8], rows=[r["row_sha256"] for r in samples], arms=arms, split="train",
        max_steps=500, seed=100, stop="native", gpu=3, render_physical_gpu=2,
        purpose="natural mechanism test; three registered starts; compare any recovery, harm, and no-trigger parity"))
    lock=(out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for r in samples:
        split=check_row(r)
        if split!="train":
            raise ValueError("Only training sources were registered")
        for arm in arms:
            with (live/".ch4_policy_gpu3.lock").open("a") as card:
                fcntl.flock(card,fcntl.LOCK_EX)
                q_live,v_live=resolve_service(q),resolve_service(v)
                if shutil.disk_usage(out).free < 8*1024**3:
                    raise RuntimeError("Insufficient output space")
                settings=json.loads((q_live/"ready.json").read_text())["env"]
                os.environ.update(settings,OPENAI_API_KEY="local",HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",CH4_PAIRED_TRACE="1",CH4_RENDER_PHYSICAL_GPU="2")
                with (out/"services.jsonl").open("a") as f:
                    print(json.dumps(dict(epoch=time.time(),uid=r["uid"],arm=arm,qwen=str(q_live),vision=str(v_live))),file=f)
                print("START",r["uid"],arm,flush=True)
                print("RESULT",json.dumps(one(r,out,arm,split,3)),flush=True)
    if not (out/"complete.json").exists():
        save(out/"complete.json",dict(episodes=len(samples),completed_arms=len(arms)*len(samples)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("cohorts","out","live"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    run(a.cohorts,a.out,a.live)
