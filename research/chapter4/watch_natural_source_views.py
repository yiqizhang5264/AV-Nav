"""Consume completed, registered native frontier-policy starts without reserving a GPU while waiting."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_bytes())


def save(path,doc):
    with path.open("x") as f:json.dump(doc,f,indent=2,allow_nan=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def available(ports):
    for port in ports:
        try:
            with socket.create_connection(("127.0.0.1",port),timeout=2):
                pass
        except OSError:
            return False
    return True


@contextmanager
def priority(a,key):
    if a.renderer_lock is None:
        yield
        return
    flag=a.renderer_lock.with_suffix(".priority")
    with flag.open("x") as f:f.write(key)
    try:
        with a.renderer_lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            yield
    finally:
        flag.unlink()


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    rt=Path(__file__).absolute().parent
    queue=a.split/"cohorts_v1/fit.jsonl"
    registered=read(a.split/"cohorts_v1/register.json")
    if digest(queue)!=registered["queues"]["fit"]["file_sha256"]:
        raise ValueError("Queue differs from registration")
    rows=[json.loads(l) for l in queue.read_text().splitlines()][:a.n]
    if len(rows)!=a.n:raise ValueError("Insufficient sealed source starts")
    paths={k:str(p) for k,p in vars(a).items() if isinstance(p,Path)}
    save(a.out/"plan.json",dict(source_rows=rows,paths=paths,queue_hash=digest(queue),models=[digest(a.model),digest(a.geom),digest(a.value)],
         max_hours=a.hours,gpu=a.gpu,criteria="One ordinary trajectory per registered UID, prefer native baseline then the frontiers-only control. Only previously sealed starts. Zero-cue episodes and failures retained. No final test data."))
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",HABITAT_SIM_LOG="quiet",MAGNUM_LOG="quiet")
    end=time.monotonic()+a.hours*3600
    completed={}; problems={}
    with (a.out/"progress.jsonl").open("x",buffering=1) as log:
        while time.monotonic()<end and len(completed)<len(rows):
            for i,r in enumerate(rows):
                key=r["row_sha256"]
                if key in completed or not a.after.exists():continue
                if i==0 and a.preexisting.exists():
                    existing=read(a.preexisting/"frozen_value.json")
                    if existing["rows"][0]["uid"]!=key:raise ValueError("Early technical sample does not match registration")
                    completed[key]={"root":str(a.preexisting),"model":str(a.preexisting/"frozen_value.json")}
                    log.write(json.dumps(dict(uid=key,**completed[key]))+"\n");continue
                name=r["scene"]+"_"+str(r["row_index"])
                candidates=[*sorted(a.cohorts.glob(f"natural_fit01/{name}_baseline/attempt_*/record.json")),
                            *sorted(a.cohorts.glob(f"single_decision_fit_*/{name}_one_frontier/attempt_*/record.json"))]
                att=next((p.parent for p in candidates if read(p).get("status")=="complete"),None)
                if att is None or not available([17661,17662]) or shutil.disk_usage(a.out).free<8*1024**3:continue
                src=read(att/"record.json")
                if src["row_sha256"]!=key:raise ValueError("Completed policy has wrong source UID")
                n=problems.get(key,0)+1
                if n>3:continue
                root=a.out/(f"{i:02d}_{name}_attempt{n:02d}")
                with priority(a,key), (a.out/(root.name+".log")).open("x") as out:
                    cmd=[sys.executable,str(rt/"natural_view_replay.py"),"--manifest",str(a.split/"manifest.json"),"--attempt",str(att),"--out",str(root),"--gpu",str(a.gpu)]
                    run=subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=att/"workspace",env=env)
                    if run.returncode==0:
                        run=subprocess.run([sys.executable,str(rt/"score_natural_views.py"),str(root),str(a.split/"manifest.json"),
                                            str(a.geom),str(a.value),str(a.model),str(root/"frozen_value.json")],stdout=out,stderr=subprocess.STDOUT,env=env)
                if run.returncode:
                    problems[key]=n
                    log.write(json.dumps(dict(uid=key,failed_attempt=n,root=str(root),returncode=run.returncode))+"\n")
                else:
                    completed[key]={"root":str(root),"model":str(root/"frozen_value.json")}
                    log.write(json.dumps(dict(uid=key,**completed[key]))+"\n")
            if len(completed)<len(rows):time.sleep(30)
    save(a.out/"terminal.json",dict(completed=completed,unavailable=[r["row_sha256"] for r in rows if r["row_sha256"] not in completed],
                                    failed_attempt_counts=problems))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for v in ("split","cohorts","out","preexisting","after","geom","value","model"):p.add_argument("--"+v,type=Path,required=True)
    p.add_argument("--renderer-lock",type=Path)
    p.add_argument("--n",type=int,default=16);p.add_argument("--hours",type=float,default=36);p.add_argument("--gpu",type=int,default=2)
    main(p.parse_args())
