"""Run the two registered paired interventions sequentially with a shared resource budget."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time

from build_episode_index import checksum
from run_aa_sentinel import CONDA, write_json
from supervise_aa_wave import health, save


ORDER=("83","56")
LIMIT=9000
MAX_KIB=2*1024**2


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_out(cmd):
    return subprocess.check_output(cmd,text=True).strip()


def used_kib(path):
    return int(cmd_out(["du","-sk",str(path)]).split()[0])


def stop_process(p):
    if p.poll() is not None:
        return
    os.killpg(p.pid,signal.SIGTERM)
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGKILL)
        p.wait(timeout=10)


def launch(cmd, cwd, env, log):
    with log.open("xb") as f:
        return subprocess.Popen(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,start_new_session=True)


def command_for_service(name, reference, services, plan):
    port=plan.get("ports", {"qwen":16360,"sam":16383,"yolov7":16384})[name]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan["gpu"]),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
             PYTHONDONTWRITEBYTECODE="1")
    if name=="qwen":
        meta=load(reference/"qwen.json")
        previous=load(reference/"qwen_02.json")
        script=Path(meta["args"][-1])
        if checksum(script)!=meta["script_sha256"] or not Path(previous["snapshot"]).is_dir():
            raise ValueError("Qwen launcher or snapshot unavailable")
        env.update(QWEN_GPU=str(plan["gpu"]),QWEN_PORT=str(port),QWEN_HOST="127.0.0.1",
                   QWEN_MODEL=previous["snapshot"],SERVED_MODEL="Qwen/Qwen3.5-9B",
                   QWEN_GPU_MEMORY_UTILIZATION=str(previous["fraction"]),QWEN_MAX_MODEL_LEN="16384")
        return ["bash",str(script)],services,env,dict(script_sha256=meta["script_sha256"],snapshot=previous["snapshot"],
                     fraction=previous["fraction"],port=port)
    meta=load(reference/(name+".json"))
    source=Path(meta["weight"]).parents[1]
    work=services/(name+"_work")
    work.mkdir()
    for link in ("data","yolov7"):
        (work/link).symlink_to((Path(meta["cwd"])/link).resolve(),target_is_directory=True)
    source_file=source/"vlfm/vlm"/(name+".py")
    if checksum(source_file)!=meta["module_sha256"] or not Path(meta["weight"]).is_file():
        raise ValueError(f"Wrong {name} deployment source or weights")
    env.update(PYTHONPATH=str(source),TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    return [str(CONDA),"-u","-m","vlfm.vlm."+name,"--port",str(port)],work,env,dict(
        weight=meta["weight"],weight_sha256=checksum(Path(meta["weight"])),source_module=str(source_file),
        module_sha256=meta["module_sha256"],source_commit=meta["service_source_commit"],port=port)


def check_budget(state, path, deadline):
    if time.time()>=deadline:
        raise TimeoutError("Shared 2.5-hour wall limit")
    size=used_kib(path)
    state["peak_output_kib"]=max(size,state.get("peak_output_kib",0))
    if size>=MAX_KIB:
        raise RuntimeError("Shared 2 GiB output limit")


def run(root,previous,exp,gpu):
    harness=exp/"harness"
    scripts=harness/"beliefmapnav_failure_research/scripts"
    ref=previous/"services"
    policy=previous/"runtime"
    if root not in exp.parents or exp==previous or not harness.is_dir():
        raise ValueError("Expected a new dedicated research worktree")
    if cmd_out(["git","-C",str(harness),"status","--porcelain","--untracked-files=no"]):
        raise ValueError("Unclean run harness")
    if cmd_out(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid","--format=csv,noheader"]):
        raise RuntimeError("Selected GPU is already in use")
    if shutil.disk_usage(exp).free<4*1024**3:
        raise RuntimeError("Insufficient output headroom")
    for port in (16360,16383,16384):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",port))
    with socket.create_connection(("127.0.0.1",14181),timeout=5):
        pass
    manifest=load(previous/"source_manifest.json")
    for rel,expected in manifest["files"].items():
        if checksum(policy/rel)!=expected:
            raise ValueError(f"Frozen upstream policy snapshot changed: {rel}")
    env=dict(load(previous/"plan.json")["env"],OPENAI_BASE_URL="http://127.0.0.1:16360/v1",
             SAM_PORT="16383",YOLOV7_PORT="16384",CUPY_SEED="100",PYTHONHASHSEED="100")
    commit=cmd_out(["git","-C",str(harness),"rev-parse","HEAD"])
    start=time.time()
    deadline=start+LIMIT
    plan=dict(order=[[i,j] for i in ORDER for j in ("control","treatment")],gpu=gpu,budget_start=start,
              wall_limit_seconds=LIMIT,output_limit_kib=MAX_KIB,harness_commit=commit,policy_root=str(policy),
              source_manifest_sha256=checksum(previous/"source_manifest.json"),env=env,
              rng="Environment and paired CuPy/hash seed 100. Qwen request/occurrence has a paired seed; matching prebranch responses are reused.",
              stop="Stop at first pair with a mismatched pre-branch state, missing endpoint, or resource failure; identical double no-trigger can advance.")
    write_json(exp/"plan.json",plan)
    services=exp/"services"
    services.mkdir()
    arms=exp/"arms"
    arms.mkdir()
    state=dict(status="starting_services",completed=[],active=None,start_unix=start,deadline=deadline,pairs={})
    status=exp/"status.json"
    save(status,state)
    owned=[]
    active=None
    try:
        for name in ("qwen","sam","yolov7"):
            cmd,cwd,service_env,meta=command_for_service(name,ref,services,plan)
            # The child timeout also releases the allocation if the supervisor disappears.
            bounded=["timeout","--signal=TERM","--kill-after=15s",str(max(1,int(deadline-time.time())))+"s",*cmd]
            p=launch(bounded,cwd,service_env,services/(name+".log"))
            owned.append(p)
            write_json(services/(name+".json"),dict(**meta,argv=bounded,cwd=str(cwd),pid=p.pid,
                       proc_start_ticks=Path(f"/proc/{p.pid}/stat").read_text().split()[21],physical_gpu=gpu))
        until=min(deadline,time.time()+750)
        while not health(env):
            if any(p.poll() is not None for p in owned) or time.time()>until:
                raise RuntimeError("Dedicated services failed readiness")
            check_budget(state,exp,deadline)
            time.sleep(5)
        state.update(ready_unix=time.time(),status="ready")
        save(status,state)
        full_env=dict(os.environ,**env)
        full_env["OPENAI_API_KEY"]="local-dummy"
        for episode in ORDER:
            uid="bxsVRursffK:"+episode
            for arm in ("control","treatment"):
                key=f"ep{episode}_{arm}"
                check_budget(state,exp,deadline)
                if not health(env):
                    raise RuntimeError("Local service unavailable before arm")
                cmd=[str(CONDA),str(scripts/"run_aa_sentinel.py"),str(root),uid,str(arms/key),"--arm",arm,
                     "--gpu",str(gpu),"--policy-root",str(policy),"--run"]
                active=launch(["timeout","--signal=TERM","--kill-after=15s",str(max(1,int(deadline-time.time())))+"s",*cmd],
                              exp,full_env,arms/(key+".launcher.log"))
                state.update(status="running",active=key,worker_pid=active.pid,arm_start_unix=time.time())
                save(status,state)
                while active.poll() is None:
                    check_budget(state,exp,deadline)
                    if any(p.poll() is not None for p in owned):
                        raise RuntimeError("Dedicated service stopped while worker active")
                    time.sleep(8)
                if active.returncode or not (arms/key/"validated.json").is_file():
                    raise RuntimeError(f"Failed or incomplete arm {key}, exit {active.returncode}")
                state["completed"].append(key)
                state["active"]=None
                save(status,state)
            out=exp/("report_ep"+episode+".json")
            command=[str(CONDA),str(scripts/"report_closed_loop_gate.py"),str(root),str(out),"--pair",uid,
                     str(arms/f"ep{episode}_control"),str(arms/f"ep{episode}_treatment"),"--plan",str(exp/"plan.json")]
            # The report independently replays native Habitat geometry with no GPU.
            hist=load(arms/f"ep{episode}_control"/"historical_runtime.json")
            sim=Path(hist["origins"]["habitat_sim"])
            egg=next((p for p in sim.parents if p.name.endswith(".egg")),None)
            report_env=dict(full_env,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
            if egg:
                report_env["PYTHONPATH"]=str(egg)+os.pathsep+report_env.get("PYTHONPATH","")
            with (exp/("report_ep"+episode+".log")).open("xb") as log:
                result=subprocess.run(command,cwd=exp,env=report_env,stdout=log,stderr=subprocess.STDOUT,
                                      timeout=max(1,int(deadline-time.time())))
            state["pairs"][episode]=dict(report=str(out),returncode=result.returncode)
            if result.returncode:
                state.update(status="pair_not_certified",stopped_after=episode)
                return
        state["status"]="finished"
    except BaseException as exc:
        state.update(status="failed",reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if active:
            stop_process(active)
        for service in reversed(owned):
            stop_process(service)
        state.update(finish_unix=time.time(),owned_services_exited=all(p.poll() is not None for p in owned),
                     final_output_kib=used_kib(exp))
        save(status,state)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for label in ("root","previous","experiment"):
        parser.add_argument(label,type=Path)
    parser.add_argument("--gpu",type=int,default=3)
    args=parser.parse_args()
    run(args.root.resolve(),args.previous.resolve(),args.experiment.resolve(),args.gpu)
