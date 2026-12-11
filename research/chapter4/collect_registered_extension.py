"""Run all frozen fit starts with the original 14-view collector, yielding the renderer to natural replays."""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

EXPECTED_COLLECTOR="c1f089f1184669c8466f5692d556239a48172a6b139c101ac518cae662a83237"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def service_id(p):
    ports=read(p/"plan.json")["ports"]
    return {key:[ports[key][s] for s in ["port","module_sha","weight_sha"]] for key in ["yolov7","sam"]}


def service_lease(root,expected):
    for plan_file in sorted(root.glob("*/plan.json"),reverse=True):
        p=plan_file.parent
        if not (p/"ready.json").is_file() or (p/"released.json").exists():continue
        plan=read(p/"plan.json")
        if not set(expected).issubset(plan.get("ports",{})):continue
        if time.time()+40>plan["start"]+plan["lease_s"] or service_id(p)!=expected:continue
        try:
            for port,*_ in expected.values():
                with socket.create_connection(("127.0.0.1",port),timeout=2):pass
        except OSError:
            continue
        return p
    return None


def main(a,v):
    manifest=read(a.manifest)
    rows=manifest["pilot"]
    if a.manifest_sha!=sha(a.manifest) or {r["fold"] for r in rows}!={"fit"} or len(rows)!=len({r["row_sha256"] for r in rows}):
        raise ValueError("Incorrect or duplicate frozen fit registration")
    expected=service_id(a.vision_reference)
    protocol=dict(manifest_sha256=a.manifest_sha,samples=rows,folds=["fit"],extended=True,
        code=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip(),
        collector_sha256=sha(a.collector),collector=str(a.collector),service_identity=expected,
        zsam_wire_sha=sha(Path(v.wire.__file__)),native_version=v.hs.__version__,gpu=a.gpu,
        view_spec="Frozen first target box from a native 12-position yaw sweep, highest score; 14 original physically executed candidate views, source masks and GT bound identically to 288/60; no Qwen; no navigation policy; full generator unchanged.")
    if a.out.exists():
        previous=read(a.out/"protocol.json")
        if not a.resume or any(previous.get(k)!=value for k,value in protocol.items() if k!="code"):
            raise ValueError("Resume provenance mismatch")
        if previous["code"]!=protocol["code"]:
            n=len(list(a.out.glob("manager_resume_*.json")))+1
            v.dump(a.out/("manager_resume_%03d.json"%n),dict(original_code=previous["code"],resumed_code=protocol["code"],
                original_protocol_sha=sha(a.out/"protocol.json"),frozen_image_collector_sha=protocol["collector_sha256"],
                reason="Lease discovery follows actual service manifests and their port, module and weight fingerprints independently of directory names."))
    else:
        a.out.mkdir(parents=True);v.dump(a.out/"protocol.json",protocol)
    assets={sc["scene"]:sc for sc in manifest["inventory"] if sc["fold"]=="fit"}
    detector=v.Services(a); flag=a.renderer_lock.with_suffix(".priority")
    manager=(a.out/"manager.lock").open("a");fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (a.out/"progress.jsonl").open("a",buffering=1) as log:
        for scene in dict.fromkeys(r["scene"] for r in rows):
            batch=[r for r in rows if r["scene"]==scene]; asset=assets[scene]
            if sha(Path(batch[0]["source"]))!=asset["source_sha256"]:raise ValueError("Source hash drift")
            with gzip.open(batch[0]["source"],"rt") as stream:ds=json.load(stream)
            labels=v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
            i=0
            while i<len(batch):
                row=batch[i];base=a.out/(scene+"_"+str(row["row_index"]))
                if (base/"result.json").exists():
                    if read(base/"result.json")["row_sha256"]!=row["row_sha256"]:raise ValueError("Prior completed row differs")
                    i+=1;continue
                lease=service_lease(a.vision_reference.parent,expected)
                if flag.exists() or not lease or v.free_gpu_mib(a.gpu)<6144 or shutil.disk_usage(a.out).free<10*1024**3:
                    time.sleep(12);continue
                with a.renderer_lock.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if flag.exists() or v.free_gpu_mib(a.gpu)<6144:continue
                    sim=v.build_sim(asset,a.gpu)
                    try:
                        while i<len(batch) and not flag.exists() and v.free_gpu_mib(a.gpu)>=2048 and service_lease(a.vision_reference.parent,expected)==lease:
                            row=batch[i];ep=ds["episodes"][row["row_index"]]
                            if v.sha(json.dumps(ep,sort_keys=True).encode())!=row["row_sha256"]:raise ValueError("Wrong registered source episode")
                            base=a.out/(scene+"_"+str(row["row_index"]))
                            if (base/"result.json").is_file():i+=1;continue
                            staging=a.out/"attempts"/row["row_sha256"];staging.mkdir(parents=True,exist_ok=True)
                            tries=sorted(staging.glob("attempt_*"))
                            if len(tries)>=3:raise RuntimeError(f"Repeated acquisition failure at {row['row_sha256']}")
                            slot=staging/("attempt_%03d"%(len(tries)+1));slot.mkdir()
                            goals=ds["goals_by_category"][Path(ep["scene_id"]).name+"_"+row["category"]]
                            mapped=v.sem.goal_mapping(sim.semantic_scene,labels,[g for g in goals if g.get("view_points")],row["category"])
                            if not mapped["aligned"]:raise ValueError("Invalid runtime goal/annotation link")
                            try:
                                result=v.run_trial(sim,ep,row,detector,slot,[q["semantic_id"] for q in mapped["goals"]],True)
                            except v.requests.RequestException as err:
                                log.write(json.dumps(dict(uid=row["row_sha256"],slot=str(slot),status=type(err).__name__,vision_lease=str(lease)))+"\n")
                                time.sleep(3);break
                            trial=slot/base.name
                            if result["row_sha256"]!=row["row_sha256"] or not (trial/"result.json").is_file():raise ValueError("Collector did not publish intended row")
                            base.symlink_to(trial)
                            log.write(json.dumps(dict(uid=row["row_sha256"],slot=str(slot),status="complete",vision_lease=str(lease)))+"\n")
                            i+=1
                    finally:
                        sim.close()
                if flag.exists():time.sleep(1)
            del ds
    if not (a.out/"outcomes.jsonl").exists():
        tmp=a.out/("outcomes.%s.tmp"%os.getpid())
        with tmp.open("x") as f:
            for row in rows:
                r=read(a.out/(row["scene"]+"_"+str(row["row_index"]))/"result.json")
                if r["row_sha256"]!=row["row_sha256"]:raise ValueError("Incomplete final index")
                f.write(json.dumps(r,allow_nan=False)+"\n")
        tmp.rename(a.out/"outcomes.jsonl")
    if not (a.out/"complete.json").exists():
        v.dump(a.out/"complete.json",dict(n=len(rows),categories=Counter(r["category"] for r in rows),outcomes_sha=sha(a.out/"outcomes.jsonl")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for s in ("manifest","out","collector","vision-reference","renderer-lock"):p.add_argument("--"+s,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--gpu",type=int,default=2)
    p.add_argument("--resume",action="store_true");p.add_argument("--yolo-port",type=int,default=17661);p.add_argument("--sam-port",type=int,default=17662)
    a=p.parse_args()
    if sha(a.collector)!=EXPECTED_COLLECTOR:raise ValueError("Changed original 14-camera collector")
    spec=importlib.util.spec_from_file_location("frozen_source_views",a.collector);v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
    runtime=read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,runtime["paths"])]
    import cv2,habitat_sim,numpy,requests
    import probe_semantic_windows as sem
    from vlfm.vlm import server_wrapper as wire
    v.np,v.cv2,v.hs,v.requests,v.sem,v.wire=numpy,cv2,habitat_sim,requests,sem,wire
    cv2.setNumThreads(1)
    main(a,v)
