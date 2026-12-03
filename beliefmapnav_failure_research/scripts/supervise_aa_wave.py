"""Run a frozen six-trajectory schedule with one worker and a shared wall-time limit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def save(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def health(env):
    try:
        with urllib.request.urlopen(env["OPENAI_BASE_URL"]+"/models",timeout=3) as response:
            models=json.load(response)["data"]
        if not any(m["id"]==env["BELIEFMAPNAV_LLM_MODEL"] for m in models):
            raise ValueError("Expected model is absent")
        for key,name in (("GROUNDING_DINO_PORT","gdino"),("SAM_PORT","mobile_sam"),("YOLOV7_PORT","yolov7")):
            req=urllib.request.Request("http://127.0.0.1:"+env[key]+"/"+name,method="OPTIONS")
            with urllib.request.urlopen(req,timeout=3) as response:
                if "POST" not in response.headers.get("Allow",""):
                    raise ValueError(f"Missing POST on {name}")
        return True
    except (OSError,ValueError,KeyError,socket.timeout):
        return False


def stop_owned_services(paths):
    stopped=[]
    for path in paths:
        obj=json.loads(path.read_text())
        pid=obj["pid"]
        proc=Path(f"/proc/{pid}/stat")
        if proc.exists() and proc.read_text().split()[21]==obj["proc_start_ticks"] and os.getpgid(pid)==pid:
            os.killpg(pid,signal.SIGTERM)
            stopped.append(pid)
    return stopped


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("research_root","experiment","harness","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--owned",type=Path,nargs="+",required=True)
    args=parser.parse_args()
    root,exp,harness,out=[p.resolve() for p in (args.research_root,args.experiment,args.harness,args.output)]
    if exp not in out.parents or root not in exp.parents or exp not in harness.parents:
        raise ValueError("Run must remain inside the dedicated experiment")
    plan=json.loads((exp/"plan.json").read_text())
    deadline=plan["budget_start"]+plan["wall_limit_seconds"]
    order=plan["order"]
    if sorted(tuple(x) for x in order)!=sorted((ep,arm) for ep in ("83","56") for arm in ("A0","A1","L")):
        raise ValueError("Schedule differs from authorized first wave")
    out.mkdir(exist_ok=False)
    launcher=harness/"beliefmapnav_failure_research/scripts/run_aa_sentinel.py"
    state=dict(start_unix=time.time(),deadline=deadline,order=order,completed=[],active=None,
               harness_commit=subprocess.check_output(["git","-C",str(harness),"rev-parse","HEAD"],text=True).strip(),
               launcher_sha256=hashlib.sha256(launcher.read_bytes()).hexdigest(),status="awaiting_services")
    state_path=out/"status.json"
    save(state_path,state)
    ready_limit=min(deadline,time.time()+900)
    while not health(plan["env"]):
        if time.time()>=ready_limit:
            state.update(status="services_not_ready",stopped_services=stop_owned_services(args.owned))
            save(state_path,state)
            raise RuntimeError("Service readiness timeout")
        time.sleep(5)
    for ep,arm in order:
        key=f"ep{ep}_{arm}"
        remaining=int(deadline-time.time())
        if remaining<=0 or not health(plan["env"]):
            state.update(status="budget_or_service_stop",stopped_services=stop_owned_services(args.owned))
            save(state_path,state)
            return 1
        cmd=["timeout","--signal=TERM","--kill-after=20s",str(remaining)+"s",sys.executable,
             str(launcher),str(root),"bxsVRursffK:"+ep,str(out/key),"--arm",arm,"--gpu","3",
             "--policy-root",plan["policy_root"],"--run"]
        with (out/(key+".launcher.log")).open("xb") as log:
            p=subprocess.Popen(cmd,env=dict(os.environ,**plan["env"]),stdout=log,stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL,cwd=exp,start_new_session=True)
            state.update(status="running",active=key,worker_pid=p.pid,arm_start_unix=time.time())
            save(state_path,state)
            code=p.wait()
        if code or not (out/key/"final_result.txt").is_file():
            state.update(status="arm_failed",failed=key,returncode=code,active=None)
            if time.time()>=deadline:
                state["stopped_services"]=stop_owned_services(args.owned)
            save(state_path,state)
            return 1
        state["completed"].append(key)
        state.update(active=None)
        save(state_path,state)
    state.update(status="finished",finish_unix=time.time(),stopped_services=stop_owned_services(args.owned))
    save(state_path,state)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
