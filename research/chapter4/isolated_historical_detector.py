"""Resume the two historical renderers against a private replica of the deployed DINO service."""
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


def redirect_worker(script, argv):
    import requests
    original = requests.sessions.Session.request
    def send(session, method, url, *args, **kwargs):
        if url == "http://127.0.0.1:14181/gdino":
            url = "http://127.0.0.1:17663/gdino"
        return original(session, method, url, *args, **kwargs)
    requests.sessions.Session.request = send
    sys.path.insert(0,str(script.parent))
    sys.argv = [str(script), *argv]
    runpy.run_path(str(script),run_name="__main__")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()


def port_ready():
    with socket.socket() as s:
        s.settimeout(.3)
        return s.connect_ex(("127.0.0.1",17663))==0


def launch(b,out):
    import fcntl
    out.mkdir(parents=True,exist_ok=True)
    guard=(out/"supervisor.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    proc=Path("/proc/1021965")
    fields=proc.joinpath("cmdline").read_bytes().decode().strip("\0").split("\0")
    if fields[3:5]!=["av_nav.dino_service","--port"] or fields[5]!="14181":
        raise ValueError("Reference detector changed")
    original_env=dict(q.split("=",1) for q in proc.joinpath("environ").read_bytes().decode().split("\0") if "=" in q)
    physical_paths=[Path("/home/zyq/AV-Nav/av_nav/dino_service.py"),
                    Path(original_env["PYTHONPATH"].split(":")[1])/"vlfm/vlm/detections.py",
                    Path(fields[fields.index("--weights")+1]),Path(fields[fields.index("--config")+1])]
    hashes={str(f):digest(f) for f in physical_paths}
    if hashes[str(physical_paths[0])]!="5afc603b7897c85c00d2b4d699006c9b6c586de7236207909feab9ec50132772":
        raise ValueError("Reference inference service changed")
    if hashes[str(physical_paths[1])]!="20eb860864a20396b300eb61a0738f4da144095e9288b4d977d6a7b02c732d09":
        raise ValueError("Reference class filter changed")
    env=os.environ.copy()
    env.update({k:v for k,v in original_env.items() if k in
        ("PYTHONPATH","CUDA_VISIBLE_DEVICES","LD_LIBRARY_PATH","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","TRANSFORMERS_CACHE","HF_HOME")})
    if env.get("CUDA_VISIBLE_DEVICES","0")!="0":raise ValueError("Original physical GPU differs from inspected GPU 0")
    env["CUDA_VISIBLE_DEVICES"]="0"
    if port_ready():raise RuntimeError("Private port is already occupied")
    avail=lambda:int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
    while avail()<7168:time.sleep(15)
    spec=dict(executable=fields[0],original_port=14181,private_port=17663,gpu=0,
              hashes=hashes,pythonpath=env["PYTHONPATH"],replica_reason="Concurrent access error in GroundingDINO.features, original processes and outputs preserved.",
              transport="Only rewrite exact original loopback DINO URL, leave JPEG, caption, GPU and inference code unchanged. Renderer lock serializes the two clients.")
    fields[5]="17663"
    stamp=str(time.time_ns())
    (out/("launch_"+stamp+".json")).write_text(json.dumps(spec,indent=2))
    log=(out/("server_"+stamp+".log")).open("x")
    service=subprocess.Popen(fields,cwd=proc.joinpath("cwd").resolve(),env=env,stdin=subprocess.DEVNULL,
                             stdout=log,stderr=subprocess.STDOUT)
    jobs=[]
    try:
        for _ in range(240):
            if service.poll() is not None:raise RuntimeError("Private detector did not start")
            if port_ready():break
            time.sleep(1)
        else:raise RuntimeError("Private detector did not become ready")
        for name, tag in (("landmark_replay01","e91e52e"),("near_views01","3d7fc84")):
            saved=json.loads((b/(name+"_launch.json")).read_text())["argv"]
            root=b.parent/"worktrees"/("ch4-"+tag)
            script=root/saved[2]
            if not script.is_file():raise FileNotFoundError(script)
            args=[saved[0],"-u",str(Path(__file__).resolve()),"worker",str(script),*saved[3:]]
            stream=(out/(name+"_"+stamp+".log")).open("x")
            procenv=os.environ.copy()
            for k in ("CUDA_VISIBLE_DEVICES","EGL_DEVICE_ID"):procenv.pop(k,None)
            procenv.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",HABITAT_SIM_LOG="quiet",MAGNUM_LOG="quiet")
            child=subprocess.Popen(args,cwd=root,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,env=procenv)
            jobs.append(child)
        codes=[j.wait() for j in jobs]
        (out/("completed_"+stamp+".json")).write_text(json.dumps(dict(exit_codes=codes)))
        if any(codes):raise RuntimeError("One or more replay workers failed")
    finally:
        for job in jobs:
            if job.poll() is None:job.terminate()
        service.terminate()
        try:service.wait(20)
        except subprocess.TimeoutExpired:service.kill();service.wait()
        log.close()


if __name__=="__main__":
    if sys.argv[1]=="worker":
        redirect_worker(Path(sys.argv[2]),sys.argv[3:])
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("base",type=Path);p.add_argument("out",type=Path)
        a=p.parse_args();launch(a.base,a.out)
