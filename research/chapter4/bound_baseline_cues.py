"""Follow all measured proposals on an original, action-bound trajectory, without making a verifier call."""
import argparse
import fcntl
import gzip
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import natural_view_replay as rp
import review_target_truth as rev
import source_views as v


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    ep_rec=rp.read(a.attempt/"record.json")
    if ep_rec["arm"]!="baseline" or ep_rec["status"]!="complete":raise ValueError("Require a completed native baseline")
    manifest=rp.read(a.manifest)
    row=next(x for x in manifest["pilot"] if x["row_sha256"]==ep_rec["row_sha256"] and x["fold"]=="fit")
    asset=next(x for x in manifest["inventory"] if x["scene"]==row["scene"])
    with gzip.open(row["source"],"rt") as f:ds=json.load(f)
    ep=ds["episodes"][row["row_index"]]
    if v.sha(json.dumps(ep,sort_keys=True).encode())!=row["row_sha256"]:raise ValueError("Source episode changed")
    prefix=[json.loads(l) for l in (a.attempt/"prefix.jsonl").read_bytes().splitlines()]
    draws=[json.loads(l) for l in (a.attempt/"draws.jsonl").read_bytes().splitlines()]
    if len(prefix)!=ep_rec["action_count"] or len(draws)!=ep_rec["review_calls"]:raise ValueError("Historical traces incomplete")
    modes={int(t):mode for t,mode,_ in re.findall(r"Step: (\d+) \| Mode: ([^|]+) \| Action: (\d+)",(a.attempt/"worker.log").read_text(errors="replace"))}
    v.dump(a.out/"protocol.json",dict(uid=row["row_sha256"],expected_steps=len(prefix),attempt=str(a.attempt),
           prefix_sha=v.sha((a.attempt/"prefix.jsonl").read_bytes()),query="All actual early and late frames, first YOLO target proposals with no confidence gate; proposed instances checked using offline masks and legal simulator pixels; Qwen uses archived request hashes only."))
    flag=a.renderer_lock.with_suffix(".priority")
    while True:
        if flag.exists() or v.free_gpu_mib(a.gpu)<6144:
            time.sleep(5);continue
        with a.renderer_lock.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if flag.exists() or v.free_gpu_mib(a.gpu)<6144:continue
            sim=v.build_sim(asset,a.gpu,policy_mesh=True)
            frames=[];cache={}
            try:
                v.set_start(sim.get_agent(0),ep)
                labels=v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
                goals=ds["goals_by_category"][Path(ep["scene_id"]).name+"_"+row["category"]]
                mapped=v.sem.goal_mapping(sim.semantic_scene,labels,[g for g in goals if g.get("view_points")],row["category"])
                if not mapped["aligned"]:raise ValueError("Wrong legal mapping")
                legal=[g["semantic_id"] for g in mapped["goals"]]
                for q in prefix:
                    hashes,_,_,rgb=rp.get_observations(sim,SimpleNamespace(**ep))
                    if hashes!=q["pre"]:raise ValueError(f"Hash binding failed at {q['t']}")
                    sem=sim.get_sensor_observations()["sem"].squeeze()
                    key=(hashes["rgb"],v.sha(sem.tobytes()))
                    if key not in cache:cache[key]=(rgb.copy(),sem.copy())
                    frames.append(key)
                    rp.step(sim,q["action"])
            finally:
                sim.close()
            break
    detector=v.Services(a)
    verified={}
    for i,(hashes,q) in enumerate(zip(frames,prefix)):
        rgb,sem=cache[hashes]
        if hashes not in verified:
            encoded,boxes=detector.target_boxes(rgb,row["category"])
            scored=[]
            for b in boxes:
                mask=detector.mask(encoded,b,sem.shape)
                by=v.offline_metrics(sem,mask,legal)
                counts=int(mask.sum())
                for obj in by:
                    inter=int(((sem==obj["instance"])&mask).sum())
                    obj["mask_purity"]=inter/counts if counts else 0
                    obj["visible_coverage"]=inter/obj["pixels"] if obj["pixels"] else 0
                scored.append(dict(box=b,mask_sha=v.sha(mask.tobytes()),legal=by,mask=mask))
            verified[hashes]=scored
        scored=verified[hashes]
        observed=[item for item in draws if item["t"]==i]
        det=[]
        for k in scored:
            entry={i:k[i] for i in ("box","mask_sha","legal")}
            if observed:entry["same_qwen_request"]=[rev.request_sha(a.api,rgb,k["mask"],v.ALIASES[row["category"]],dd["model"])==dd["request"] for dd in observed]
            det.append(entry)
        frames[i]=dict(t=i,mode=modes[i],action=q["action"],gps=q["gps"],rgb=hashes[0],semantic=hashes[1],
                       legal_visible={str(n):int((sem==n).sum()) for n in legal},detections=det,qwen=observed)
    v.dump(a.out/"trace.json",dict(uid=row["row_sha256"],source_scene=row["scene"],category=row["category"],row_index=row["row_index"],
        n=len(frames),unique_cameras=len(cache),legal=legal,rows=frames))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--attempt",required=True,type=Path);p.add_argument("--renderer-lock",required=True,type=Path);p.add_argument("--gpu",type=int,default=2)
    p.add_argument("--yolo-port",type=int,default=17661);p.add_argument("--sam-port",type=int,default=17662);a=p.parse_args()
    runtime=rp.read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,runtime["paths"])]
    import cv2,habitat_sim,numpy,requests,magnum
    from habitat.tasks.nav.nav import EpisodicCompassSensor,EpisodicGPSSensor,HeadingSensor
    import probe_semantic_windows as sem
    from vlfm.vlm import server_wrapper as wire
    v.np,v.cv2,v.hs,v.requests,v.sem,v.wire=numpy,cv2,habitat_sim,requests,sem,wire
    rp.mn,rp.HeadingSensor,rp.EpisodicCompassSensor,rp.EpisodicGPSSensor=magnum,HeadingSensor,EpisodicCompassSensor,EpisodicGPSSensor
    pth=v.RESEARCH/"experiments/aa_wave1_20261203_01/runtime/vlfm/vlm/openai_api.py";spec=importlib.util.spec_from_file_location("historical_qwen_api",pth)
    a.api=importlib.util.module_from_spec(spec);spec.loader.exec_module(a.api)
    cv2.setNumThreads(1)
    main(a)
