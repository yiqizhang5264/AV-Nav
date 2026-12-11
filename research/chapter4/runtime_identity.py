"""Bind paired workers to their historical imports, deployment artifacts and local services."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess

from source_pair import digest,save,REF,POLICY,HIST,PYTHON


def file(p):
    return dict(path=str(p),resolved=str(p.resolve()),bytes=p.stat().st_size,sha256=digest(p))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("qwen",type=Path)
    ap.add_argument("vision",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    q=json.loads((a.qwen/"plan.json").read_text())["ports"]["qwen"]
    vision=json.loads((a.vision/"plan.json").read_text())["ports"]
    snapshot=Path(q["model"])
    weights=[POLICY/"data"/v for v in ("pointnav_weights.pth","sam2.1_b.pt","rednet_semmap_mp3d_40.pth",
            "groundingdino_swint_ogc.pth","yolov7-e6e.pt","mobile_sam.pt","dummy_policy.pth")]
    weights.append(Path.home()/".cache/clip/ViT-B-32.pt")
    listeners=subprocess.check_output(["ss","-lptn","sport = :14181"],text=True)
    pid=int(re.search(r"pid=(\d+)",listeners).group(1))
    proc=Path("/proc")/str(pid)
    cwd=(proc/"cwd").resolve()
    # Record script/weight paths only, never a service's credentials or full environment.
    argv=[x.decode() for x in (proc/"cmdline").read_bytes().split(b"\0") if x]
    resources=[]
    for arg in argv:
        if arg.endswith((".py",".pth",".yaml")):
            p=Path(arg) if Path(arg).is_absolute() else cwd/arg
            if p.is_file():resources.append(file(p))
    if "-m" in argv:
        name=argv[argv.index("-m")+1]
        paths=[cwd]
        for entry in (proc/"environ").read_bytes().split(b"\0"):
            if entry.startswith(b"PYTHONPATH="):
                paths.extend(Path(p) for p in entry[11:].decode().split(":") if p)
        for root in paths:
            module=root/(name.replace(".","/")+".py")
            if module.is_file():
                resources.append(file(module))
                break
    record=dict(host=socket.gethostname(),worker_python=PYTHON,imports=json.loads(HIST.read_text()),
        historical_source_manifest=file(REF/"source_manifest.json"),gpu=subprocess.check_output(
        ["nvidia-smi","--query-gpu=index,name,uuid,driver_version,memory.total","--format=csv,noheader"],text=True).splitlines(),
        deployment_weights=[file(p) for p in weights],vision=vision,qwen_launch=q,
        qwen_snapshot=[file(p) for p in sorted(snapshot.iterdir()) if p.is_file()],
        dino_listener=dict(pid=pid,exe=str((proc/"exe").resolve()),cwd=str(cwd),resources=resources))
    save(a.out,record)


if __name__=="__main__":
    main()
