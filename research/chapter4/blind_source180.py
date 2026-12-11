"""Collect a single source observation per locked episode; no branch endpoint is evaluated."""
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
import subprocess
import sys
import time


def digest(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_bytes())


def write(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,indent=2,allow_nan=False)


def module(p,name):
    spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def bootstrap(collector):
    if digest(collector.read_bytes())!="c1f089f1184669c8466f5692d556239a48172a6b139c101ac518cae662a83237":raise ValueError("unrecognized image collector")
    v=module(collector,"verified_view_probes")
    runtime=read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,runtime["paths"])]
    import cv2,habitat_sim,numpy,requests
    import probe_semantic_windows as sem
    from vlfm.vlm import server_wrapper as wire
    v.np,v.cv2,v.hs,v.requests,v.sem,v.wire=numpy,cv2,habitat_sim,requests,sem,wire
    cv2.setNumThreads(1)
    return v


def capture(v,sim,ep,row,det,base):
    np=v.np
    agent=sim.get_agent(0);v.set_start(agent,ep)
    for turn in range(12):
        obs=sim.get_sensor_observations();rgb=v.rgb_only(obs)
        encoded,boxes=det.target_boxes(rgb,row["category"])
        if boxes or turn==11:break
        agent.act(3)
    depth=obs["depth"].squeeze()
    norm=(np.clip(depth,.5,5.)-.5)/4.5
    mask=det.mask(encoded,boxes[0],depth.shape) if boxes else np.zeros(depth.shape,dtype=bool)
    if not np.isfinite(norm).all():raise ValueError("invalid simulator normalized depth")
    if not v.cv2.imwrite(str(base/"source.png"),v.cv2.cvtColor(rgb,v.cv2.COLOR_RGB2BGR)):raise OSError("image write failed")
    np.savez_compressed(base/"source.npz",depth_norm=norm.astype(np.float32),predicted_mask=mask)
    result=dict(row_sha256=row["row_sha256"],category=row["category"],scan_turns=turn,acquired=bool(boxes),target_boxes=boxes,
                source_image="source.png",source_arrays="source.npz",rgb_sha256=digest(rgb.tobytes()),
                depth_norm_sha256=digest(norm.astype(np.float32).tobytes()),mask_sha256=digest(mask.tobytes()),
                npz_sha256=digest((base/"source.npz").read_bytes()),png_sha256=digest((base/"source.png").read_bytes()))
    write(base/"result.json",result)
    return result


def collect(a,v,lease):
    reg=read(a.registration/"manifest.json");seal=read(a.registration/"seal.json")
    if digest((a.registration/"manifest.json").read_bytes())!=seal["manifest_sha"]:raise ValueError("queue SHA changed")
    public=a.out/"source";public.mkdir(exist_ok=True)
    worker=a.out/"source_worker";worker.mkdir(exist_ok=True)
    lock_owner=(worker/"manager.lock").open("a")
    fcntl.flock(lock_owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    det=v.Services(a);expected=lease.service_id(a.vision)
    meta=dict(manifest_sha256=seal["manifest_sha"],source_collector_sha=digest(a.collector.read_bytes()),
              visual_identity=expected,normalization="(clip(raw_depth,0.5,5.0)-0.5)/4.5, float32",
              shared_lock=str(a.lock),priority=str(a.lock.with_suffix(".priority")),code=digest(Path(__file__).read_bytes()),
              schema="Only source RGB, clipped normalized depth, first target-frame top SAM mask, sorted native YOLO boxes, scan-turn count. When no cue in 12 headings, retain last yaw RGB-D and zero mask. No native pose, GT, uncensored depth, future observation or Qwen result.")
    pp=worker/"provenance.json"
    if pp.exists() and read(pp)!=json.loads(json.dumps(meta)):raise ValueError("source collection changed")
    if not pp.exists():write(pp,meta)
    last_scene=None
    with (worker/"events.jsonl").open("a",buffering=1) as log:
        for idx,row in enumerate(reg["rows"]):
            uid=row["row_sha256"];final=public/uid
            if (final/"result.json").exists():
                if read(final/"result.json")["row_sha256"]!=uid:raise ValueError("wrong saved source")
                continue
            if row["scene"]!=last_scene:
                with gzip.open(row["source"],"rt") as f: ds=json.load(f)
                last_scene=row["scene"]
            ep=ds["episodes"][row["row_index"]]
            if digest(json.dumps(ep,sort_keys=True).encode())!=uid:raise ValueError("selected episode changed")
            acquired=False
            while not acquired:
                priority=a.lock.with_suffix(".priority")
                if priority.exists() or not lease.service_lease(a.vision.parent,expected) or v.free_gpu_mib(a.gpu)<4096:
                    time.sleep(5);continue
                if shutil.disk_usage(public).free<6*1024**3:raise RuntimeError("insufficient remaining storage")
                with a.lock.open("r+") as handle:
                    fcntl.flock(handle,fcntl.LOCK_EX)
                    generation=lease.service_lease(a.vision.parent,expected)
                    if priority.exists() or generation is None or v.free_gpu_mib(a.gpu)<4096:continue
                    tries=worker/uid;tries.mkdir(exist_ok=True)
                    attempt=tries/f"attempt_{len(list(tries.glob('attempt_*')))+1:03d}"
                    if attempt.name>"attempt_003":raise RuntimeError("three unresolved capture attempts: "+uid)
                    attempt.mkdir()
                    sim=v.build_sim(reg["inventory"][row["scene"]],a.gpu)
                    try:
                        t=time.monotonic();capture(v,sim,ep,row,det,attempt)
                    except v.requests.RequestException as err:
                        log.write(json.dumps(dict(uid=uid,attempt=str(attempt),error=type(err).__name__))+"\n")
                        continue
                    finally:
                        sim.close()
                    # Rename on the same filesystem publishes one complete public source atomically.
                    attempt.rename(final)
                    log.write(json.dumps(dict(uid=uid,ordinal=idx,lease=str(generation),collection_s=time.monotonic()-t))+"\n")
                    acquired=True
                time.sleep(.15)
    records=[read(public/r["row_sha256"]/"result.json") for r in reg["rows"]]
    records.sort(key=lambda x:x["row_sha256"])
    index=public/"sources.jsonl"
    serialized="".join(json.dumps(r,sort_keys=True,allow_nan=False)+"\n" for r in records).encode()
    if index.exists() and index.read_bytes()!=serialized:raise ValueError("source index changed")
    if not index.exists():index.write_bytes(serialized)
    marker=dict(n=len(records),acquired=sum(r["acquired"] for r in records),sources_sha256=digest(serialized),
                manifest_sha256=seal["manifest_sha"],file_schema=meta["schema"],normalization=meta["normalization"])
    if not (public/"ready.json").exists():write(public/"ready.json",marker)
    print(marker,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("registration","out","collector","lease_helper","vision","lock"):p.add_argument(key,type=Path)
    p.add_argument("--gpu",type=int,default=2);p.add_argument("--yolo-port",type=int,default=17661);p.add_argument("--sam-port",type=int,default=17662)
    a=p.parse_args();leases=module(a.lease_helper,"frozen_lease");v=bootstrap(a.collector);collect(a,v,leases)
