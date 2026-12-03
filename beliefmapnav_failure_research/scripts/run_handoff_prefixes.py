"""Record unmodified decisions for two preselected handoff cases, with separate source and time limits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import time

from build_episode_index import checksum
from run_aa_sentinel import CONDA, indexed, write_json
from supervise_aa_wave import health, save
from supervise_closed_loop_gate import command_for_service, launch, stop_process, used_kib, cmd_out


CASES={"bxsVRursffK:81":105,"bxsVRursffK:52":125}
PORTS={"qwen":16460,"sam":16483,"yolov7":16484}


class EndPrefix(Exception):
    pass


def worker(out,uid,options):
    import closed_loop_gate as gate
    from openai.resources.chat.completions import Completions
    original=Completions.create

    def record(client,*args,**kwargs):
        if args or kwargs.get("stream") or kwargs["model"]!=os.environ["BELIEFMAPNAV_LLM_MODEL"]:
            raise ValueError("Unexpected model call")
        digest=hashlib.sha256(json.dumps(kwargs,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
        response=original(client,**kwargs)
        with (out/"qwen_calls.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(request_sha256=digest,response_sha256=hashlib.sha256(response.model_dump_json().encode()).hexdigest()))+"\n")
        return response
    Completions.create=record
    class Passive(gate.Recorder):
        def call(self,marker,p,v):
            if marker=="begin" and p._num_steps>=CASES[uid]:
                raise EndPrefix()
            return super().call(marker,p,v)

    observer=Passive(out/"observer.jsonl",uid,out/"gate.jsonl",out/"prefix.jsonl","control")
    sys.meta_path.insert(0,gate.Loader(observer))
    sys.argv=["vlfm.run",*options]
    try:
        runpy.run_module("vlfm.run",run_name="__main__",alter_sys=True)
        status="natural_terminal"
    except EndPrefix:
        status="prefix_cap"
    except BaseException:
        observer.close(False)
        raise
    observer.close(status=="natural_terminal")
    if observer.gate.n:
        raise ValueError("Control arm issued a release")
    write_json(out/"diagnostic_end.json",dict(uid=uid,status=status,prior_actions=len(observer.completed),
        gate=observer.gate.first,spatial_hits=observer.hits,release_count=observer.gate.n))


def launch_case(root,exp,uid,env,prior,gpu):
    scripts=Path(__file__).resolve().parent
    row=indexed(root,uid,"matched_handoff")
    policy=prior/"runtime"
    dest=exp/"arms"/("ep"+uid.split(":")[1])
    selector=[str(CONDA),str(scripts/"run_aa_sentinel.py"),str(root),uid,str(dest),"--cohort","matched_handoff",
              "--arm","control","--gpu",str(gpu),"--policy-root",str(policy)]
    with (exp/"arms"/(dest.name+"_selector.log")).open("xb") as f:
        subprocess.run(selector,cwd=exp,env=env,stdout=f,stderr=f,check=True,timeout=110)
    launcher=json.loads((dest/"launch.json").read_text())
    options=launcher["argv"][launcher["argv"].index("habitat_baselines.test_episode_count=1"):]
    hist=json.loads((dest/"historical_runtime.json").read_text())
    work=dest/"workspace"
    case_env=dict(env,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=os.pathsep.join([str(work)]+[s for s in hist["paths"] if s]),
                  BMN_AA_POLICY_ROOT=str(policy),gpu_id="0",gpu_num="1",result_path=str(dest),start_split=row["global_index"],
                  end_split=str(int(row["global_index"])+1),HYDRA_FULL_ERROR="1",BELIEFMAPNAV_DISABLE_THINKING="1",
                  BELIEFMAPNAV_SAM2_WEIGHTS=str(Path(row["source_root"])/"data/sam2.1_b.pt"))
    cmd=[str(CONDA),"-u",str(Path(__file__).resolve()),"--worker",str(dest),uid,*options]
    write_json(dest/"passive_launch.json",dict(uid=uid,argv=cmd,seed=100,cupy_seed=100,python_hash_seed=100,worker_dir=str(work),
             step_limit=CASES[uid],policy_sha256=launcher["policy_sha256"],source=checksum(Path(__file__)),qwen="native unmodified call"))
    return dest,cmd,case_env


def run(root,exp,gpu):
    prior=root/"experiments/aa_wave1_20261203_01"
    harness=exp/"harness"
    if root not in exp.parents or Path(__file__).resolve().parents[2]!=harness or cmd_out(["git","-C",str(harness),"status","--porcelain","--untracked-files=no"]):
        raise RuntimeError("Expected a fixed clean experiment checkout")
    for rel,digest in json.loads((prior/"source_manifest.json").read_text())["files"].items():
        if checksum(prior/"runtime"/rel)!=digest:raise ValueError("Deployed source changed: "+rel)
    if cmd_out(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid","--format=csv,noheader"]):
        raise RuntimeError("Requested GPU is in use")
    for pt in PORTS.values():
        with socket.socket() as s:s.bind(("127.0.0.1",pt))
    with socket.create_connection(("127.0.0.1",14181),timeout=3):pass
    if os.statvfs(exp).f_bavail*os.statvfs(exp).f_frsize<2*1024**3:raise RuntimeError("Insufficient remaining disk")
    start=time.time()
    deadline=start+1200
    plan=dict(gpu=gpu,ports=PORTS,start=start,deadline=deadline,output_limit_kib=1572864,cases=CASES,
        commit=cmd_out(["git","-C",str(harness),"rev-parse","HEAD"]),source_manifest_sha256=checksum(prior/"source_manifest.json"),
        mode="passive native baseline, separate historical identity/action/visibility comparison")
    write_json(exp/"plan.json",plan)
    services=exp/"services"
    services.mkdir()
    (exp/"arms").mkdir()
    env=dict(os.environ,**json.loads((prior/"plan.json").read_text())["env"])
    env.update(CUPY_SEED="100",PYTHONHASHSEED="100",OPENAI_API_KEY="local-dummy",OPENAI_BASE_URL="http://127.0.0.1:16460/v1",SAM_PORT="16483",YOLOV7_PORT="16484")
    owned=[];active=None
    state=dict(status="starting",completed=[],active=None)
    def check():
        if time.time()>=deadline or used_kib(exp)>=plan["output_limit_kib"] or any(p.poll() is not None for p in owned):
            raise RuntimeError("Stopped at time, storage or service bound")
    def wrap(cmd):return ["timeout","--signal=TERM","--kill-after=12s",str(max(1,int(deadline-time.time())))+"s",*cmd]
    try:
        save(exp/"status.json",state)
        for name in ("qwen","sam","yolov7"):
            cmd,cwd,service_env,meta=command_for_service(name,prior/"services",services,plan)
            p=launch(wrap(cmd),cwd,service_env,services/(name+".log"))
            owned.append(p)
            write_json(services/(name+".json"),dict(meta,pid=p.pid,cwd=str(cwd),physical_gpu=gpu,argv=cmd))
        while not health(env):
            check()
            if time.time()>start+210:raise RuntimeError("Local model services did not become ready")
            time.sleep(3)
        state["ready_unix"]=time.time()
        for uid in CASES:
            check()
            dest,cmd,worker_env=launch_case(root,exp,uid,env,prior,gpu)
            active=launch(wrap(cmd),dest/"workspace",worker_env,dest/"worker.log")
            state.update(status="running",active=uid,pid=active.pid)
            save(exp/"status.json",state)
            while active.poll() is None:
                check()
                time.sleep(3)
            if active.returncode or not (dest/"diagnostic_end.json").exists():raise RuntimeError("Incomplete "+uid)
            end=json.loads((dest/"diagnostic_end.json").read_text())
            if end["uid"]!=uid or (end["status"]=="prefix_cap" and end["prior_actions"]!=CASES[uid]):raise ValueError("Invalid recorded span")
            state["completed"].append(uid)
        state.update(status="complete",active=None)
    except BaseException as exc:
        state.update(status="failed",reason=str(exc))
        raise
    finally:
        if active is not None:stop_process(active)
        for p in reversed(owned):stop_process(p)
        state.update(finish=time.time(),output_kib=used_kib(exp),owned_services_exited=all(p.poll() is not None for p in owned))
        save(exp/"status.json",state)


if __name__=="__main__":
    if sys.argv[1:2]==["--worker"]:
        worker(Path(sys.argv[2]),sys.argv[3],sys.argv[4:])
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("root",type=Path);p.add_argument("exp",type=Path);p.add_argument("--gpu",type=int,required=True)
        a=p.parse_args()
        run(a.root.resolve(),a.exp.resolve(),a.gpu)

