"""Compare native and compact output in the paired-request canonical navigation worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from resume_episode import atomic_json, file_hash
from service_generation import immutable_hash,resolve_service


def read(p):return json.loads(p.read_bytes())


def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def gate32(path):
    a,b=(read(path)[k] for k in ("native","compact"))
    return {k:a[k]==b[k] for k in ("action_sha256","action_mode_sha256","metrics","steps","reviews","state_hash")}


def jsonlines(path):return [json.loads(s) for s in path.read_bytes().splitlines()]


def compare(native,compact):
    def detail(path):
        trace=read(path/"output_trace.json");outcome=read(path/"outcome.json")
        features=[{k:v for k,v in rec.items() if k!="elapsed_s"} for rec in trace["records"]]
        prefixes=[{k:v for k,v in rec.items() if k!="elapsed_s"} for rec in jsonlines(path/"prefix.jsonl")]
        requests=[{k:v for k,v in rec.items() if k not in ("elapsed_s","seconds")} for rec in jsonlines(path/"draws.jsonl")]
        return dict(outcome=outcome,features=features,prefixes=prefixes,requests=requests,reviews=trace["reviews"],
                 suppressed=trace["suppressed"],hashes={n:file_hash(path/n) for n in ["identity.json","launch.json","output_trace.json","draws.jsonl","prefix.jsonl","outcome.json","final_result.txt"]})
    a,b=detail(native),detail(compact)
    checks={k:a["outcome"][k]==b["outcome"][k] for k in ["action_sha256","action_mode_sha256","metrics","identity","steps"]}
    checks.update(prefix=a["prefixes"]==b["prefixes"],state=a["features"]==b["features"],qwen_seeded_requests=a["requests"]==b["requests"],
          nonempty_qwen=bool(a["requests"] and a["reviews"]),qwen_native_args=a["reviews"]==b["reviews"],
          suppression=a["suppressed"]==0 and b["suppressed"]>0,observations=len(a["prefixes"])==len(a["features"])==a["outcome"]["steps"])
    different=[]
    for x,y in zip(a["features"],b["features"]):
        altered=[k for k in set(x)|set(y) if x.get(k)!=y.get(k)]
        if altered:different.append(dict(frame=x["frame"],fields=sorted(altered)))
    return dict(passed=all(checks.values()),checks=checks,first_differences=different[:5],
                native=str(native),compact=str(compact),steps=a["outcome"]["steps"],requests=len(a["requests"]),
                source_native=a["hashes"],source_compact=b["hashes"],native_request_sequence_sha=fingerprint(a["requests"]),
                compact_request_sequence_sha=fingerprint(b["requests"]))


def main(a):
    a.out.mkdir(exist_ok=True)
    cfg=dict(scene="6imZUJGRUq4",row=36468,split="train",budget=56,arm="baseline",seed=100,physical_policy_gpu=3,
             physical_render_gpu=2,voxel="bounded",paired_requests=True,runner=str(a.runner),runner_sha=file_hash(a.runner),
             probe_sha=file_hash(a.probe),service_identity=immutable_hash(a.services),selector="Known training prefix with first native Qwen at t51, includes at least one real seeded request.",
             first32=str(a.first32),lock=str(a.lock))
    plan=a.out/"plan.json"
    if plan.exists() and read(plan)!=cfg:raise ValueError("Gate plan changed")
    if not plan.exists():atomic_json(plan,cfg)
    report=a.out/"comparison.json"
    if report.exists():return
    while not a.first32.is_file():time.sleep(15)
    first=gate32(a.first32)
    if not all(first.values()):
        atomic_json(report,dict(passed=False,stage="prior32",checks=first));return
    products={}
    for mode in ["native","compact"]:
        for d in sorted(a.out.glob(mode+"_attempt_*")):
            if (d/"comparison.json").exists():products[mode]=d/mode;break
        while mode not in products:
            try:[resolve_service(p) for p in a.services]
            except (RuntimeError,OSError):time.sleep(30);continue
            dst=a.out/(mode+"_attempt_"+str(time.time_ns()))
            cmd=[sys.executable,"-u",str(a.probe),str(a.runner),str(dst),str(a.lock),cfg["scene"],str(cfg["row"]),
                 "--gpu","3","--cap",str(cfg["budget"]),"--modes",mode,"--wait-for-lock","--services",*map(str,a.services)]
            env=dict(os.environ,CH4_PAIRED_TRACE="1",CH4_RENDER_PHYSICAL_GPU="2",CH4_NATIVE_VOXEL_MEMORY="0",
                     OPENAI_API_KEY="local",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            env.pop("CH4_INITIAL_FORK",None)
            with (a.out/(dst.name+".log")).open("xb") as log:
                proc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode==0 and (dst/"comparison.json").exists():products[mode]=dst/mode
            else:
                # Retain every failed attempt. Different errors can be inspected while
                # the independent scheduler remains asleep during service transitions.
                failures=list(a.out.glob(mode+"_attempt_*.log"))
                if len(failures)>=3:raise RuntimeError(f"{mode} smoke failed in three preserved attempts")
                time.sleep(45)
            time.sleep(5)
    result=compare(products["native"],products["compact"])
    result.update(prior32_checks=first,prior32_sha=file_hash(a.first32),plan_sha=file_hash(plan));atomic_json(report,result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("first32","runner","probe","lock","out"):p.add_argument(key,type=Path)
    p.add_argument("--services",nargs="+",type=Path,required=True);main(p.parse_args())
