"""Launch one bounded sensor-to-decision prefix in an isolated fixed checkout; finish at the first eligible gate."""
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
from run_aa_sentinel import CONDA, write_json
from supervise_closed_loop_gate import command_for_service, launch, stop_process, used_kib


def paired_response(source,dest,uid):
    from openai.resources.chat.completions import Completions
    from openai.types.chat import ChatCompletion
    records=[json.loads(line) for line in source.read_text().splitlines()]
    def create(client,*args,**kwargs):
        if args or kwargs.get("stream") or not records:
            raise RuntimeError("No same-request reference response")
        row=records.pop(0)
        raw=json.dumps(kwargs,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
        if row["uid"]!=uid or hashlib.sha256(raw).hexdigest()!=row["request_sha256"] or not row["pre_branch"]:
            raise ValueError("Qwen request differs from the archived prefix")
        with dest.open("a",encoding="utf8") as f:
            f.write(json.dumps({k:row[k] for k in ("uid","request_sha256","occurrence","seed")})+"\n")
        return ChatCompletion.model_validate(row["response"])
    Completions.create=create


def worker(dest,tape,uid,opts):
    from restore_dispatch import install,ProbeFinished
    rec=install(dest,uid,160)
    paired_response(tape,dest/"response_matches.jsonl",uid)
    sys.argv=["vlfm.run",*opts]
    try:
        runpy.run_module("vlfm.run",run_name="__main__",alter_sys=True)
    except ProbeFinished:
        pass
    finally:
        rec.close(False)
    if not (dest/"diagnostic_end.json").exists():
        write_json(dest/"diagnostic_end.json",dict(status="normal_terminal_before_probe_finished",gate=rec.gate.first,prior_actions=len(rec.completed)))


def supervisor(root,out,gpu):
    from run_aa_sentinel import indexed
    from supervise_closed_loop_gate import cmd_out
    uid="bxsVRursffK:83"
    prior=root/"experiments/aa_wave1_20261203_01"
    old=root/"experiments/blacklist_closed_loop_20261203_01"
    scripts=Path(__file__).resolve().parent
    if scripts.parents[1]!=out/"harness" or root not in out.parents:
        raise ValueError("Requires the isolated run harness")
    if cmd_out(["git","-C",str(out/"harness"),"status","--porcelain","--untracked-files=no"]):
        raise RuntimeError("Uncommitted run harness")
    row=indexed(root,uid)
    policy=prior/"runtime"
    for rel,digest in json.loads((prior/"source_manifest.json").read_text())["files"].items():
        if checksum(policy/rel)!=digest:
            raise ValueError("Deployed snapshot changed: "+rel)
    facts={"gpu":gpu}
    env=dict(os.environ,**json.loads((prior/"plan.json").read_text())["env"])
    env.update(CUPY_SEED="100",PYTHONHASHSEED="100",OPENAI_API_KEY="local-dummy",OPENAI_BASE_URL="http://127.0.0.1:16360/v1",
               SAM_PORT="16383",YOLOV7_PORT="16384")
    if cmd_out(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid","--format=csv,noheader"]):
        raise RuntimeError("Requested GPU is in use")
    for port in (16383,16384):
        with socket.socket() as s:
            s.bind(("127.0.0.1",port))
    with socket.create_connection(("127.0.0.1",14181),timeout=3):
        pass
    start=time.time()
    deadline=start+900
    services=out/"services"
    services.mkdir()
    dest=out/"arm"
    reference=old/"arms/ep83_control/qwen_draws.jsonl"
    write_json(out/"plan.json",dict(uid=uid,gpu=gpu,start=start,deadline=deadline,max_decisions=160,max_output_kib=1310720,
               reference_qwen_sha256=checksum(reference),source_manifest_sha256=checksum(prior/"source_manifest.json"),
               harness_commit=cmd_out(["git","-C",str(out/"harness"),"rev-parse","HEAD"]),policy_root=str(policy),
               mode="original policy only, first eligible gate, one uninterrupted decision then two restorations"))
    owned=[]
    active=None
    state={"status":"failed"}
    try:
        for name in ("sam","yolov7"):
            cmd,cwd,env_service,info=command_for_service(name,prior/"services",services,facts)
            bounded=["timeout","--signal=TERM","--kill-after=12s",str(int(deadline-time.time()))+"s",*cmd]
            p=launch(bounded,cwd,env_service,services/(name+".log"))
            owned.append(p)
            write_json(services/(name+".json"),dict(info,pid=p.pid,argv=bounded))
        # Reuse the verified dataset selector and isolated workspace setup. Its --run is deliberately absent.
        selector=[str(CONDA),str(scripts/"run_aa_sentinel.py"),str(root),uid,str(dest),"--arm","control",
                  "--gpu",str(gpu),"--policy-root",str(policy)]
        with (out/"selector.log").open("xb") as f:
            subprocess.run(selector,cwd=out,env=env,stdout=f,stderr=f,check=True,timeout=150)
        def ready():
            try:
                for port in (16383,16384):
                    with socket.create_connection(("127.0.0.1",port),timeout=1):
                        pass
                return True
            except OSError:
                return False
        while not ready():
            if any(p.poll() is not None for p in owned) or time.time()>start+130:
                raise RuntimeError("Dedicated vision services did not become ready")
            time.sleep(2)
        work=dest/"workspace"
        hist=json.loads((dest/"historical_runtime.json").read_text())
        env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join([str(work)]+[s for s in hist["paths"] if s]),
                   CUDA_VISIBLE_DEVICES=str(gpu),BMN_AA_POLICY_ROOT=str(policy),gpu_id="0",gpu_num="1",result_path=str(dest),
                   start_split=row["global_index"],end_split=str(int(row["global_index"])+1),HYDRA_FULL_ERROR="1",
                   BELIEFMAPNAV_DISABLE_THINKING="1",BELIEFMAPNAV_SAM2_WEIGHTS=str(Path(row["source_root"])/"data/sam2.1_b.pt"))
        opts=json.loads((dest/"launch.json").read_text())["argv"]
        opts=opts[opts.index("habitat_baselines.test_episode_count=1"):]
        cmd=[str(CONDA),"-u",str(Path(__file__).resolve()),"--worker",str(dest),str(reference),uid,*opts]
        bounded=["timeout","--signal=TERM","--kill-after=12s",str(max(1,int(deadline-time.time())))+"s",*cmd]
        write_json(dest/"restore_launch.json",dict(argv=cmd,cwd=str(work),gpu=gpu,seed=100,tape_sha256=checksum(reference),options=opts))
        active=launch(bounded,work,env,dest/"worker.log")
        print("worker started",active.pid,flush=True)
        while active.poll() is None:
            if any(p.poll() is not None for p in owned) or time.time()>deadline or used_kib(out)>1310720:
                raise RuntimeError("Stopped at time, storage or service bound")
            time.sleep(3)
        if active.returncode or not (dest/"diagnostic_end.json").exists():
            raise RuntimeError("Incomplete diagnostic worker, exit "+str(active.returncode))
        state.update(status="complete",termination=json.loads((dest/"diagnostic_end.json").read_text()))
    except BaseException as exc:
        state["reason"]=str(exc)
        raise
    finally:
        if active is not None:
            stop_process(active)
        for p in reversed(owned):
            stop_process(p)
        write_json(out/"exit.json",dict(state,finish=time.time(),output_kib=used_kib(out),
                   owned_services_exited=all(p.poll() is not None for p in owned)))


if __name__=="__main__":
    if sys.argv[1:2]==["--worker"]:
        worker(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5:])
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument("root",type=Path)
        parser.add_argument("out",type=Path)
        parser.add_argument("--gpu",default=3,type=int)
        args=parser.parse_args()
        supervisor(args.root.resolve(),args.out.resolve(),args.gpu)

