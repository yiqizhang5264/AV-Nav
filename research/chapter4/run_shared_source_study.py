"""Join frozen source decisions, render their union once, then serially verify every reached top mask."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from lock_shared_source_actions import lock


def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(a):
    scripts=Path(__file__).resolve().parent; source=a.base/"source";locked=a.base/"locked"
    gates=[source/"ready.json",a.root/"locked.json",a.relay/"seal.json"]
    while not all(p.is_file() for p in gates):time.sleep(12)
    ready,rs,ss=map(read,gates)
    if ready["sources_sha256"]!=rs["src_sha"] or ready["sources_sha256"]!=ss["source_index_sha"]:
        raise ValueError("the two decisions did not use identical released source inputs")
    if rs["model_sha"]!="3ceb2a9d30587d358f2181032d6b90f1a36a20539879856dd91978057a7a2388" or ss["method_sha"]!="d81f4312f292bda21de75433c02d987ef72509c9a40b556184e2e15461226102":
        raise ValueError("source-only method version differs from registered protocol")
    if not (locked/"locked.json").is_file():
        lock(source,a.root/"commands.jsonl",rs["choices_sha"],a.relay/"actions.jsonl",ss["action_sha"],locked)
    full=read(locked/"locked.json")
    if full["root_sha"]!=rs["choices_sha"] or full["relay_sha"]!=ss["action_sha"]:
        raise ValueError("joined choices drift")
    real=a.base/"endpoints"
    if not (real/"complete.json").exists():
        subprocess.run([sys.executable,"-u",str(scripts/"execute_shared_source_actions.py"),str(a.base),str(locked),str(real),
            str(a.collector),str(a.lease_helper),str(a.vision),str(a.gpu_lock)],check=True)
    rev=a.base/"confirmations"
    if not (rev/"complete.json").exists():
        subprocess.run([sys.executable,"-u",str(scripts/"shared_source_confirmations.py"),str(real),str(locked),str(rev),
            str(a.deployment),str(a.review_helper),str(a.review_lock),"--caches",str(a.cache)],check=True)
    print("finished registered views and confirmations",sha(rev/"complete.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","root","relay","collector","lease_helper","vision","gpu_lock","deployment","review_helper","review_lock","cache"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
