"""Record the actual capacity available for another policy without touching any CUDA context."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time


def nvidia(kind,columns):
    raw=subprocess.check_output(["nvidia-smi",f"--query-{kind}="+",".join(columns),
        "--format=csv,noheader,nounits"],text=True)
    return list(csv.reader(raw.splitlines(),skipinitialspace=True))


def probe():
    names=("index","uuid","memory.total","memory.used","memory.free","utilization.gpu")
    devices={uid:dict(index=int(idx),total_mib=int(total),used_mib=int(used),free_mib=int(free),
                     gpu_percent=int(util),policy_processes=[]) for idx,uid,total,used,free,util in nvidia("gpu",names)}
    for uid,pid,amount in nvidia("compute-apps",("gpu_uuid","pid","used_memory")):
        try:args=(Path("/proc")/pid/"cmdline").read_bytes().split(b"\0")
        except (PermissionError,FileNotFoundError,ProcessLookupError):continue
        module=next((Path(a.decode(errors="replace")).name for a in args if a.endswith(b".py")),None)
        if module in ("source_pair.py","recoverable_native.py","output_smoke.py") and b"worker" in args:
            devices[uid]["policy_processes"].append(dict(pid=int(pid),used_mib=int(amount)))
    return dict(utc=datetime.now(timezone.utc).isoformat(),gpu=sorted(devices.values(),key=lambda x:x["index"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    p.add_argument("--samples",type=int,default=120);p.add_argument("--period",type=float,default=30)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"samples.jsonl").open("x",buffering=1) as f:
        for k in range(a.samples):
            print(json.dumps(probe()),file=f)
            if k+1<a.samples:time.sleep(a.period)
    (a.out/"complete.json").write_text(json.dumps(dict(samples=a.samples,period_s=a.period)))
