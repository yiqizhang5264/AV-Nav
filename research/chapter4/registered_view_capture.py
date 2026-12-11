"""Run a precommitted source-view measurement and release frozen pose forecasts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def verify(reg):
    for key,file in reg["paths"].items():
        if hashlib.sha256(Path(file).read_bytes()).hexdigest()!=reg["sha256"][key]:
            raise ValueError("Registration fingerprint changed: "+key)


def main(args):
    reg=json.loads(args.registration.read_bytes())
    run=Path(reg["out"]);cap=Path(args.collector)
    verify(reg)
    if run.exists() or subprocess.check_output(["git","-C",str(cap),"rev-parse","HEAD"],text=True).strip()!=reg["collector_commit"]:
        raise ValueError("Run path already exists or collector checkout is not the preregistered commit")
    end=time.monotonic()+args.wait_minutes*60
    while not args.after.is_file():
        if time.monotonic()>end:
            raise TimeoutError("Resource queue did not reach its preceding analysis marker")
        time.sleep(10)
    verify(reg)
    command=[sys.executable,"-u","research/chapter4/source_views.py","--manifest",reg["paths"]["dev_queue"],
             "--out",str(run),"--gpu",str(args.gpu),"--per-category",str(reg["per_category"]),"--fold",reg["fold"],
             "--start-free-mib","6144","--running-floor-mib","2048"]
    if reg["extended"]:
        command.append("--extended")
    subprocess.run(command,cwd=cap,check=True)
    forecast=run/"surface_predictions_ad5379c.json"
    subprocess.run([sys.executable,reg["paths"]["surface_forecaster"],str(run),str(forecast)],check=True)
    with (run/"frozen_predictions_ready.json").open("x") as h:
        json.dump(dict(registration_sha256=hashlib.sha256(args.registration.read_bytes()).hexdigest(),
                       forecasts_sha256=hashlib.sha256(forecast.read_bytes()).hexdigest()),h)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registration",type=Path,required=True);p.add_argument("--collector",type=Path,required=True)
    p.add_argument("--after",type=Path,required=True);p.add_argument("--gpu",type=int,default=2)
    p.add_argument("--wait-minutes",type=int,default=90)
    for k,v in (("OPENBLAS_NUM_THREADS","1"),("OMP_NUM_THREADS","1"),("HABITAT_SIM_LOG","quiet"),("MAGNUM_LOG","quiet")):
        os.environ[k]=v
    main(p.parse_args())
