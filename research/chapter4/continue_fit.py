"""Resume the registered training experiment after service leases expire.

The supervisor only creates runs under its own allocation. It does not stop
existing services or retry unexplained evaluator exceptions.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from services import free, ready
from source_pair import PYTHON, save, digest


def spawn(command, log, **kwargs):
    with log.open("xb") as stream:
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True, **kwargs)


def lease_running(folder, kind):
    if not (folder/"ready.json").is_file() or (folder/"released.json").exists():
        return False
    plan = json.loads((folder/"plan.json").read_text())
    if time.time() >= plan["start"]+plan["lease_s"]:
        return False
    checks = [(17660,"v1/models")] if kind=="qwen" else [(17661,"yolov7"),(17662,"mobile_sam")]
    return all(ready(port, route) for port,route in checks)


def lease(root, state, script, kind, previous):
    candidates = [previous,*sorted(root.glob(f"renew_{kind}_*"))]
    live = [p for p in candidates if p.is_dir() and lease_running(p,kind)]
    if live:
        return live[-1]
    # Existing process can still be starting or shutting down. Its owner retains the port.
    for p in candidates:
        if not p.is_dir() or (p/"released.json").exists():
            continue
        plan=p/"plan.json"
        if plan.is_file():
            meta=json.loads(plan.read_text())
            if time.time() < meta["start"]+meta["lease_s"]+30:
                return None
    gpu, minimum = (2,21900) if kind=="qwen" else (1,3800)
    if free(gpu)<minimum or not ready(14181,"gdino"):
        return None
    now = str(time.time_ns())
    dest = root/f"renew_{kind}_{now}"
    args = [PYTHON,"-u",str(script),str(dest),"--qgpu","2","--vision-gpu","1","--base","17660",
            "--seconds","43200","--kind",kind,"--memory-fraction","0.44"]
    proc = spawn(args,state/f"{dest.name}.log")
    print("LEASE",kind,proc.pid,dest,flush=True)
    for _ in range(125):
        if lease_running(dest,kind):
            return dest
        if proc.poll() is not None:
            raise RuntimeError(f"Service startup exited. Inspect {dest} and its supervisor log")
        time.sleep(5)
    raise TimeoutError(f"Service startup deadline: {dest}")


def follow_registered(root, state, old_repo, repo, cohorts):
    # Offsets select the first registered episode in each of four distinct fit scenes.
    jobs=[("natural_fit01",old_repo,0,["baseline","direct","active"])]
    jobs += [(f"single_decision_fit_{offset:02d}",repo,offset,["one_frontier","one_direct","one_review"])
             for offset in (0,4,8,12)]
    run_plan = dict(fit_queue_sha256=digest(cohorts/"fit.jsonl"),jobs=[
        dict(name=name,code=subprocess.check_output(["git","-C",str(wt),"rev-parse","HEAD"],text=True).strip(),
             offset=offset,arms=arms) for name,wt,offset,arms in jobs])
    spec=state/"plan.json"
    if spec.exists():
        if json.loads(spec.read_text())!=run_plan: raise ValueError("Supervisor plan mismatch")
    else: save(spec,run_plan)
    q0=root/"qwen04"
    v0=root/"vision03"
    for name,wt,offset,arms in jobs:
        out=root/name
        while not (out/"completed.json").exists():
            # An already running fixed-commit evaluator owns its wave. Let it finish.
            if (out/"run.lock").exists():
                with (out/"run.lock").open("a") as lock:
                    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(30)
                        continue
            if (out/"completed.json").exists(): break
            q=lease(root,state,repo/"services.py","qwen",q0)
            v=lease(root,state,repo/"services.py","vision",v0)
            if not q or not v:
                time.sleep(45)
                continue
            cmd=[PYTHON,"-u",str(wt/"cohort_wave.py"),str(cohorts),"fit",str(out),"--qwen",str(q),
                 "--vision",str(v),"--offset",str(offset),"--count","1","--gpu","3","--arms",*arms]
            log=state/f"{name}_{time.time_ns()}.log"
            print("RUN",name,"qwen",q.name,"vision",v.name,flush=True)
            p=spawn(cmd,log,env=dict(os.environ,CH4_RENDER_PHYSICAL_GPU="2"))
            code=p.wait()
            if code and lease_running(q,"qwen") and lease_running(v,"vision"):
                raise RuntimeError(f"Evaluator exited {code} with healthy services. Inspect {log}")
        print("DONE",name,flush=True)
        # The natural result is auditable without writing into a policy attempt.
        for target in arms[1:]:
            audit=state/f"{name}_{arms[0]}_{target}.json"
            if not audit.exists():
                valid = []
                for arm in (arms[0],target):
                    records=list(out.glob(f"*_{arm}/attempt_*/record.json"))
                    if len(records)!=1: raise ValueError(f"Unexpected completed attempts for {name}/{arm}")
                    valid.append(records[0].parent)
                subprocess.run([PYTHON,str(repo/"paired_audit.py"),*map(str,valid),str(audit)],check=True)
    if not (state/"complete.json").exists(): save(state/"complete.json",{"completed_jobs":len(jobs)})
    for kind in ("qwen","vision"):
        for folder in root.glob(f"renew_{kind}_*"):
            if folder.is_dir() and lease_running(folder,kind):
                # These leases are owned by this allocation. They may also serve a
                # separately registered offline study, so retain their explicit TTL.
                print("REMAINING_LEASE",folder,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("state",type=Path)
    p.add_argument("natural_worker",type=Path)
    p.add_argument("cohorts",type=Path)
    a=p.parse_args()
    a.state.mkdir(parents=True,exist_ok=True)
    lock=(a.state/"supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    follow_registered(a.root,a.state,a.natural_worker,Path(__file__).resolve().parent,a.cohorts)
