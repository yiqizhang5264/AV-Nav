"""Continue a CPU-only ray robustness panel after a native-kernel case exception."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


def main(a):
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    d=json.loads(a.cases.read_text())
    jobs=[(k,r) for k in ("fit","development") for r in d[k]]
    a.logs.mkdir(parents=True,exist_ok=False)
    results={}
    while len(results)<len(jobs):
        for fold,r in jobs:
            uid=r["row_sha256"]
            if uid in results:continue
            dest=a.out/(uid+".json")
            if dest.exists():
                row=json.loads(dest.read_text());assert row["row_sha256"]==uid
                results[uid]={"status":"available","fold":fold}
                continue
            if not all((a.cache/(uid+"_"+p+".json")).exists() for p in ["stay","left"]):continue
            subset={k:([r] if fold==k else []) for k in ("fit","development")}
            selection=a.logs/(uid+"_input.json")
            selection.write_text(json.dumps(subset))
            cmd=[sys.executable,str(a.wt/"research/chapter4/depth_dtype_replay.py"),"--station","--cases",str(selection),
                 "--cache",str(a.cache),"--out",str(a.out)]
            with (a.logs/(uid+".log")).open("x") as f:
                p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=str(a.wt),
                    env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2",
                         "OPENBLAS_NUM_THREADS":"1","PYTHONFAULTHANDLER":"1"})
            status="available" if p.returncode==0 and dest.exists() else "native_error"
            results[uid]=dict(status=status,returncode=p.returncode,fold=fold)
        (a.logs/"progress.json").write_text(json.dumps(results,indent=2))
        if len(results)<len(jobs):time.sleep(25)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("wt","cases","cache","out","logs"):p.add_argument("--"+n,type=Path,required=True)
    main(p.parse_args())
