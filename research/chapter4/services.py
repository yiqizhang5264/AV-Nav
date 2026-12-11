"""Lease locally hosted deployment services to paired trials, then release owned children."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

from source_pair import REF, ROOT, SCRIPTS, PYTHON, POLICY, digest, save


def ready(port, route):
    method = "GET" if route=="v1/models" else "OPTIONS"
    try:
        req=urllib.request.Request(f"http://127.0.0.1:{port}/{route}",method=method)
        with urllib.request.urlopen(req, timeout=3) as response:
            if method=="GET":
                return any(x["id"]=="Qwen/Qwen3.5-9B" for x in json.load(response)["data"])
            return "POST" in response.headers.get("Allow","")
    except (OSError, ValueError):
        return False


def free(gpu):
    return int(subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=memory.free",
        "--format=csv,noheader,nounits"],text=True))


def run(a):
    out=a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ps=[]
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
    gpu_mem={gpu:free(gpu) for gpu in (a.qgpu,a.vision_gpu)}
    if a.qgpu==a.vision_gpu or (a.kind!="vision" and gpu_mem[a.qgpu]<21500) or (a.kind!="qwen" and gpu_mem[a.vision_gpu]<3600):
        raise RuntimeError(f"Dedicated service headroom unavailable {gpu_mem}")
    targets=[(0,"qwen",a.qgpu)] if a.kind=="qwen" else [(1,"yolov7",a.vision_gpu),(2,"sam",a.vision_gpu)]
    if a.kind=="all":
        targets.insert(0,(0,"qwen",a.qgpu))
    for j,_,_ in targets:
        with socket.socket() as s:
            s.bind(("127.0.0.1",a.base+j))
    if not ready(14181,"gdino"):
        raise RuntimeError("Historical DINO service is not ready")
    manifest=json.loads((REF/"source_manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if digest(POLICY/name)!=sha:
            raise ValueError("Policy snapshot changed: "+name)
    start=time.time()
    plan={"commit":subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],
           text=True).strip(),"start":start,"lease_s":a.seconds,"gpu_free_mib":gpu_mem,"ports":{}}
    previous=REF/"services"
    qref=ROOT/"experiments/ep42_20261210.OUvSiQ/qwen_retry/launch.json"
    try:
        for j,name,gpu in targets:
            port=a.base+j
            work=out/name
            work.mkdir()
            uuid=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid",
                                "--format=csv,noheader"],text=True).strip()
            child_env=dict(env,CUDA_VISIBLE_DEVICES=uuid)
            if name=="qwen":
                # This vLLM version parses CUDA_VISIBLE_DEVICES as integer ordinals.
                child_env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=str(gpu))
                cmd=json.loads(qref.read_text())["cmd"].copy()
                cmd[cmd.index("--port")+1]=str(port)
                cmd[cmd.index("--gpu-memory-utilization")+1]=str(a.memory_fraction)
                prefix=Path(cmd[0]).parents[1]
                child_env["LD_LIBRARY_PATH"]=os.pathsep.join(filter(None, (str(prefix/"lib"),
                                                         child_env.get("LD_LIBRARY_PATH"))))
                child_env["PATH"]=str(prefix/"bin")+os.pathsep+child_env["PATH"]
                meta=dict(launch_source=digest(qref),model=cmd[cmd.index("--model")+1])
            else:
                rec=json.loads((previous/(name+".json")).read_text())
                weights=Path(rec["weight"])
                module_root=weights.parents[1]
                mod=module_root/f"vlfm/vlm/{name}.py"
                if digest(mod)!=rec["module_sha256"]:
                    raise ValueError(f"Service {name} source changed")
                for link in ("data","yolov7"):
                    (work/link).symlink_to((Path(rec["cwd"])/link).resolve())
                child_env.update(PYTHONPATH=str(module_root),TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
                cmd=[PYTHON,"-u","-m","vlfm.vlm."+name,"--port",str(port)]
                meta=dict(module=str(mod),module_sha=digest(mod),weight_sha=digest(weights),weights=str(weights))
            with (work/"service.log").open("xb") as log:
                proc=subprocess.Popen(["timeout","--kill-after=15s",str(a.seconds)+"s",*cmd],cwd=work,
                    env=child_env,start_new_session=True,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            ps.append(proc)
            plan["ports"][name]=dict(gpu=gpu,port=port,cmd=cmd,pid=proc.pid,**meta)
        save(out/"plan.json",plan)
        routes=[(a.base+j,("v1/models","yolov7","mobile_sam")[j]) for j,_,_ in targets]
        while time.time()-start<min(600,a.seconds):
            if any(p.poll() is not None for p in ps):
                raise RuntimeError(f"Service startup exit: {[p.poll() for p in ps]}")
            if all(ready(*item) for item in routes):
                break
            time.sleep(3)
        else:
            raise TimeoutError("Model readiness deadline")
        save(out/"ready.json",dict(t=time.time(),env=dict(OPENAI_BASE_URL=f"http://127.0.0.1:{a.base}/v1",
            BELIEFMAPNAV_LLM_MODEL="Qwen/Qwen3.5-9B",YOLOV7_PORT=str(a.base+1),
            SAM_PORT=str(a.base+2),GROUNDING_DINO_PORT="14181",BLIP2ITM_PORT="14182")))
        while time.time()-start<a.seconds and not (out/"release.request").exists():
            if any(p.poll() is not None for p in ps):
                raise RuntimeError("Owned service exited")
            time.sleep(3)
    except BaseException as exc:
        save(out/"error.json",dict(error=repr(exc)))
        raise
    finally:
        for p in ps:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
        for p in ps:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL)
                p.wait()
        save(out/"released.json",dict(t=time.time(),codes=[p.poll() for p in ps]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--qgpu",type=int,required=True)
    p.add_argument("--vision-gpu",type=int,required=True)
    p.add_argument("--base",type=int,required=True)
    p.add_argument("--seconds",type=int,required=True)
    p.add_argument("--kind",choices=["all","vision","qwen"],default="all")
    p.add_argument("--memory-fraction",type=float,default=.44)
    run(p.parse_args())
