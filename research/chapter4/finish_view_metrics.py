"""Finalize a completed collection using frozen scoring tools, without occupying a GPU."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main(a):
    deadline=time.monotonic()+a.timeout_minutes*60
    while not (a.run/"complete.json").exists():
        if time.monotonic()>deadline:
            raise TimeoutError("Collection not complete within finalizer lease")
        if a.producer_pid and not Path(f"/proc/{a.producer_pid}").exists():
            raise RuntimeError("Collector exited without its completeness record")
        time.sleep(20)
    here=Path(__file__).resolve().parent
    code=sys.executable
    jobs=[("metrics.json",[code,str(here/"summarize_source_views.py"),str(a.run),str(a.geometry)]),
          ("endpoint_sensitivity.json",[code,str(here/"source_endpoint_sensitivity.py"),str(a.run/"outcomes.jsonl")]),
          ("surface_predictions_ad5379c.json",[code,str(here/"partial_surface_forecast.py"),str(a.run)]),
          ("surface_results_ad5379c.json",[code,str(here/"evaluate_partial_surface.py"),str(a.run),str(a.run/"surface_predictions_ad5379c.json")])]
    for filename,args in jobs:
        target=a.run/filename
        if target.exists():
            raise FileExistsError(f"Result already exists, will not replace {target}")
        cmd=[*args,str(target)]
        if filename=="metrics.json" and a.expansion_manifest:
            cmd.extend(["--expansion-manifest",str(a.expansion_manifest),"--queue",str(a.queue)])
        subprocess.run(cmd,check=True)
    with (a.run/"metrics_complete.json").open("x") as f:
        json.dump({"files":[job[0] for job in jobs],"code":subprocess.check_output(
            ["git","-C",str(here),"rev-parse","HEAD"],text=True).strip()},f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--geometry",type=Path,required=True)
    p.add_argument("--producer-pid",type=int)
    p.add_argument("--expansion-manifest",type=Path)
    p.add_argument("--queue",type=Path)
    p.add_argument("--timeout-minutes",type=int,default=120)
    args=p.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    os.environ["OMP_NUM_THREADS"]="1"
    main(args)
