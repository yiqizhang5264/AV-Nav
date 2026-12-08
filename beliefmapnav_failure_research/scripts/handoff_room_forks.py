"""At the completed first worker boundary, transfer the remaining queue to a fixed new harness."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from run_aa_sentinel import CONDA, write_json


def cmdline(pid):
    return Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("batch",type=Path)
    a=p.parse_args()
    b=a.batch.resolve()
    d=b/"policy_forks"
    first=d/"ep91_original/fork.jsonl"
    plan=json.loads((d/"plan.json").read_text())
    status=json.loads((d/"status.json").read_text())
    if status["active"]!="ep91_original" or status["state"]!="running":
        raise RuntimeError("first arm must still be active")
    worker=int(status["worker_pid"])
    parent=int(Path(f"/proc/{worker}/stat").read_text().split()[3])
    scheduler_path=str(b/"harness_policy/beliefmapnav_failure_research/scripts/run_room_forks.py")
    if scheduler_path not in cmdline(parent) or str(b) not in cmdline(parent):
        raise RuntimeError("unrecognized scheduler identity")
    if str(d/"ep91_original") not in cmdline(worker) or "p53SfW6mjZe:91" not in cmdline(worker):
        raise RuntimeError("unrecognized first policy worker")
    new=Path(__file__).resolve().with_name("run_room_forks.py")
    if new==Path(scheduler_path) or plan["approved_batch"]!=str(b):
        raise RuntimeError("switch requires a distinct fixed checkout and the same approved resources")
    end=None
    with first.open() as f:
        while time.time()<plan["deadline_epoch"]:
            line=f.readline()
            if line:
                row=json.loads(line)
                if row["event"]=="end":
                    end=row
                    break
            else:
                if not Path(f"/proc/{parent}").exists():
                    raise RuntimeError("original supervisor exited before the arm footer")
                time.sleep(.12)
    if end is None:
        raise TimeoutError("no arm footer before deadline")
    # The footer is emitted by the worker only after the complete evaluator has
    # returned (or the alignment gate has failed). Never signal the worker.
    if scheduler_path not in cmdline(parent):
        raise RuntimeError("scheduler identity changed at the boundary")
    os.kill(parent,signal.SIGSTOP)
    retired=False
    try:
        if (d/"ep91_bedroom").exists():
            raise RuntimeError("second arm has already started; leave the original supervisor intact")
        limit=min(plan["deadline_epoch"],time.time()+120)
        while Path(f"/proc/{worker}/stat").exists() and time.time()<limit:
            if Path(f"/proc/{worker}/stat").read_text().split()[2]=="Z": break
            time.sleep(.2)
        if Path(f"/proc/{worker}/stat").exists() and Path(f"/proc/{worker}/stat").read_text().split()[2]!="Z":
            raise RuntimeError("first worker is still running after its footer")
        os.kill(parent,signal.SIGTERM)
        os.kill(parent,signal.SIGCONT)
        retired=True
    finally:
        if not retired:
            os.kill(parent,signal.SIGCONT)
    todo=["91_bedroom","50_original","50_bedroom"]
    if end["status"]!="natural_terminal" or not end.get("activated"):
        todo.insert(0,"91_original")
    cmd=[str(CONDA),"-u",str(new),str(a.root),str(b),"--deadline",str(plan["deadline_epoch"]),
         "--output","policy_forks_continued","--condition","historical_xy_when_missing","--arms",*todo]
    write_json(b/"scheduler_handoff.json",dict(first_arm_footer=end, original_scheduler=parent,
               finished_worker=worker, retired_after_worker_exit=retired, time=time.time(),
               next_arms=todo, cmd=cmd))
    subprocess.run(cmd,check=True)


if __name__=="__main__":
    main()
