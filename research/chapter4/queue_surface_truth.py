"""Serialize offline truth renders after the foreground view collection finishes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def run(a):
    end=time.monotonic()+60*a.wait_minutes
    while not a.after.is_file():
        if time.monotonic()>end:
            raise TimeoutError("Foreground collection has not produced its finalization marker")
        time.sleep(20)
    here=Path(__file__).resolve().parent
    for run,manifest in a.job:
        truth=run/"verified_observed_surface_v1"
        subprocess.run([sys.executable,str(here/"observed_surface_labels.py"),str(run),str(manifest),str(truth),
                        "--gpu",str(a.gpu),"--start-mib",str(a.start_mib),"--floor-mib",str(a.floor_mib)],check=True)
        subprocess.run([sys.executable,str(here/"score_surface_alignment.py"),str(run/"surface_predictions_ad5379c.json"),
                        str(truth),str(truth/"alignment.json")],check=True)
        print("Verified",run,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--after",type=Path,required=True)
    p.add_argument("--job",type=Path,nargs=2,action="append",required=True)
    p.add_argument("--wait-minutes",type=int,default=120)
    p.add_argument("--gpu",type=int,default=2);p.add_argument("--start-mib",type=int,default=6144);p.add_argument("--floor-mib",type=int,default=2048)
    for k,v in (("OPENBLAS_NUM_THREADS","1"),("OMP_NUM_THREADS","1"),("HABITAT_SIM_LOG","quiet"),("MAGNUM_LOG","quiet")):
        os.environ[k]=v
    run(p.parse_args())
