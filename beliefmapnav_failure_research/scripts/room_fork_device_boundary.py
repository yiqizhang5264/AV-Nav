"""Optionally migrate both ep50 arms together after the ep91 pair has exited."""
import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

from run_aa_sentinel import CONDA, write_json
from handoff_room_forks import cmdline


def sample():
    lines=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.free,utilization.gpu",
                                  "--format=csv,noheader,nounits"],text=True).splitlines()
    out={}
    for line in lines:
        i,name,free,util=[x.strip() for x in line.split(",")]
        out[i]={"name":name,"free_mib":int(free),"use_pct":int(util)}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("batch",type=Path)
    a=p.parse_args()
    b=a.batch.resolve();d=b/"policy_forks_continued"
    old=b/"harness_policy_contingency/beliefmapnav_failure_research/scripts/run_room_forks.py"
    plan=json.loads((d/"plan.json").read_text())
    limit=plan["deadline_epoch"]
    while time.time()<limit:
        info=json.loads((d/"status.json").read_text())
        if info["state"]=="running" and info["active"]=="ep91_bedroom": break
        if info["state"] in ("completed","interrupted"):
            raise RuntimeError("pair did not reach the anchor arm")
        time.sleep(2)
    else:
        return
    worker=int(info["worker_pid"]);parent=int(Path(f"/proc/{worker}/stat").read_text().split()[3])
    if str(old) not in cmdline(parent) or str(d/"ep91_bedroom") not in cmdline(worker):
        raise RuntimeError("unrecognized scheduler or worker")
    path=d/"ep91_bedroom/fork.jsonl"
    while not path.exists() and time.time()<limit: time.sleep(.2)
    with path.open() as f:
        while time.time()<limit:
            line=f.readline()
            if line and json.loads(line).get("event")=="end": break
            if not line:
                if not Path(f"/proc/{parent}").exists(): raise RuntimeError("original queue exited")
                time.sleep(.1)
        else: return
    if str(old) not in cmdline(parent): raise RuntimeError("scheduler identity changed")
    os.kill(parent,signal.SIGSTOP)
    resume=True
    evidence=dict(original_scheduler=parent,finished_ep91_worker=worker,wall_limit=limit)
    try:
        if (d/"ep50_original").exists(): raise RuntimeError("ep50 has already started")
        exit_limit=min(time.time()+90,limit)
        while Path(f"/proc/{worker}/stat").exists() and time.time()<exit_limit:
            if Path(f"/proc/{worker}/stat").read_text().split()[2]=="Z": break
            time.sleep(.2)
        if Path(f"/proc/{worker}/stat").exists() and Path(f"/proc/{worker}/stat").read_text().split()[2]!="Z":
            raise RuntimeError("ep91 worker still running at its footer")
        readings=[]
        for k in range(4):
            readings.append(sample())
            if k<3: time.sleep(1)
        u3=statistics.median(v["3"]["use_pct"] for v in readings)
        u0=statistics.median(v["0"]["use_pct"] for v in readings)
        free=min(v["0"]["free_mib"] for v in readings)
        migrate=free>=20480 and u3-u0>=20 and all(r["0"]["name"]==r["3"]["name"] for r in readings)
        evidence.update(sample_time=time.time(),readings=readings,median_gpu3=u3,median_gpu0=u0,
                        minimum_free_gpu0=free,decision="use_gpu0" if migrate else "keep_gpu3")
        write_json(b/"device_boundary.json",evidence)
        if not migrate: return
        os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
        resume=False
    finally:
        if resume: os.kill(parent,signal.SIGCONT)
    script=Path(__file__).resolve().with_name("run_room_forks.py")
    subprocess.run([str(CONDA),"-u",str(script),str(a.root),str(b),"--deadline",str(limit),
                    "--output","policy_forks_ep50","--condition","historical_xy_when_missing",
                    "--arms","50_original","50_bedroom","--gpu","0"],check=True)


if __name__=="__main__":
    main()
