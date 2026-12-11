"""Follow an existing append-only natural camera intervention across service rotations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from continue_fit import lease_running
from reference_checks import active_lease
from source_pair import PYTHON


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("worker",type=Path)
    a=p.parse_args()
    meta=json.loads((a.out/"plan.json").read_text())
    code=subprocess.check_output(["git","-C",str(a.worker.parent),"rev-parse","HEAD"],text=True).strip()
    if code!=meta["code"]:raise ValueError("Use the original frozen camera evaluator")
    root=a.out.parent
    manager=(a.out/"resume.lock").open("a")
    fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (a.out/"completed.json").is_file():
        with (a.out/"run.lock").open("a") as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(20)
                continue
        q=active_lease(root,"qwen04","qwen")
        v=active_lease(root,"vision03","vision")
        if not q or not v:
            time.sleep(30)
            continue
        args=[PYTHON,"-u",str(a.worker),str(a.source),meta["uid"],str(a.out),"--arms",*meta["schedule"],
              "--qwen",str(q),"--vision",str(v),"--gpu","3"]
        log=a.out/f"resume_{time.time_ns()}.log"
        with log.open("xb") as stream:
            result=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,
                                  env=dict(os.environ,CH4_RENDER_PHYSICAL_GPU="2"))
        if result.returncode and lease_running(q,"qwen") and lease_running(v,"vision"):
            raise RuntimeError(f"Non-lease failure: {log}")
