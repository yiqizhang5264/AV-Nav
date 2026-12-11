"""Bind archived verifier requests and boxes to independently rerendered legal instances."""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import natural_view_replay as replay
import source_views as v


def request_sha(api, image, mask, label, model):
    capture=[]
    def record(**kwargs):
        capture.append(v.sha(json.dumps(kwargs,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])
    client=object.__new__(api.OpenAI_API)
    client.model=model
    client.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    client.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=record)))
    contours,_=v.cv2.findContours(mask.astype("uint8"),v.cv2.RETR_TREE,v.cv2.CHAIN_APPROX_SIMPLE)
    marked=v.cv2.drawContours(image.copy(),contours,-1,(255,0,0),2)
    client.detection_refinement(marked,label)
    return capture[0]


def box_iou(bb,mask):
    y,x=v.np.where(mask)
    if not len(y):
        return 0
    gt=[x.min(),y.min(),x.max()+1,y.max()+1]
    inter=max(0,min(gt[2],bb[2])-max(gt[0],bb[0]))*max(0,min(gt[3],bb[3])-max(gt[1],bb[1]))
    areas=(gt[2]-gt[0])*(gt[3]-gt[1])+(bb[2]-bb[0])*(bb[3]-bb[1])
    return float(inter/(areas-inter))


def main(a,attempt,out):
    ident=replay.read(attempt/"identity.json")
    arm=replay.read(attempt/"record.json")
    row=next(r for r in a.man["pilot"] if r["row_sha256"]==arm["row_sha256"] and r["fold"]=="fit")
    asset=next(x for x in a.man["inventory"] if x["scene"]==row["scene"])
    with gzip.open(row["source"],"rt") as f: dataset=json.load(f)
    ep=dataset["episodes"][row["row_index"]]
    v.check(v.sha(json.dumps(ep,sort_keys=True).encode())==row["row_sha256"],"Different registered source")
    prefixes=[json.loads(l) for l in (attempt/"prefix.jsonl").read_text().splitlines()]
    obs=[json.loads(l) for l in next(attempt.glob("ch4_*.jsonl")).read_text().splitlines()]
    obs={q["t"]:q["candidates"] for q in obs if q["event"]=="observations"}
    draws=[json.loads(l) for l in (attempt/"draws.jsonl").read_text().splitlines()]
    v.check(len(prefixes)==arm["action_count"] and len(draws)==arm["review_calls"],"Incomplete historical trace")
    draw_times={q["t"] for q in draws}
    times=draw_times | (set(range(51,71)) if arm["arm"]=="active" else set())
    v.wait_for_memory(a.gpu,6144)
    sim=v.build_sim(asset,a.gpu,policy_mesh=True)
    frames={}; signed=[]; first_mismatch=None
    try:
        v.set_start(sim.get_agent(0),ep)
        for s in prefixes:
            t=s["t"]
            h,_,_,rgb=replay.get_observations(sim,SimpleNamespace(**ep))
            if h!=s["pre"]:
                first_mismatch=dict(t=t,actual=h,expected=s["pre"]); break
            signed.append(t)
            if t in times:
                frames[t]=(rgb.copy(),sim.get_sensor_observations()["sem"].squeeze().copy())
            replay.step(sim,s["action"])
        out.mkdir()
        v.dump(out/"binding.json",dict(arm=arm["arm"],attempt=str(attempt),row_sha256=row["row_sha256"],sha_prefix=v.sha((attempt/"prefix.jsonl").read_bytes()),
               bound=len(signed),expected=len(prefixes),first_mismatch=first_mismatch))
        if first_mismatch:
            return
        table=v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
        goals=[g for g in dataset["goals_by_category"][Path(ep["scene_id"]).name+"_"+row["category"]] if g.get("view_points")]
        mapping=v.sem.goal_mapping(sim.semantic_scene,table,goals,row["category"])
        v.check(mapping["aligned"],"Runtime instance inventory mismatch")
        legal=[g["semantic_id"] for g in mapping["goals"]]
    finally:
        sim.close()
    detector=v.Services(a)
    cache={}; records=[]
    for t,(rgb,lab) in frames.items():
        sha=v.sha(rgb.tobytes()); image_sha=sha
        if sha not in cache: cache[sha]=detector.target_boxes(rgb,row["category"])
        encoded,returned=cache[sha]
        ref=[q for q in draws if q["t"]==t]
        item=dict(t=t,action=prefixes[t]["action"],rgb_sha=sha,depth_hash=prefixes[t]["pre"]["depth"],semantic_sha=v.sha(lab.tobytes()),
                  legal_visible={str(n):int((lab==n).sum()) for n in legal},history_draws=ref,boxes=[])
        for cand in obs.get(t,[]):
            b=cand["box"]
            norm=v.np.asarray([640,480,640,480])
            candidates=[x for x in returned if v.np.max(v.np.abs(x["xyxy"]/norm-v.np.asarray(b)))<.000011]
            exact=[x for x in candidates if abs(x["confidence"]-cand["score"])<1e-6]
            p=exact[0] if len(exact)==1 else {"xyxy":list(norm*v.np.asarray(b))}
            mask=detector.mask(encoded,p,lab.shape)
            metrics=v.offline_metrics(lab,mask,legal)
            for z in metrics:
                seg=lab==z["instance"]
                z["mask_intersection"]=int((mask&seg).sum())
                z["box_vs_visible_bbox_iou"]=box_iou(p["xyxy"],seg)
            ids,counts=v.np.unique(lab[mask],return_counts=True)
            top=sorted(((int(n),int(c),table.get(int(n),{}).get("category")) for n,c in zip(ids,counts)),key=lambda v:-v[1])[:4]
            hashes=[request_sha(a.api,rgb,mask,v.ALIASES[row["category"]],q["model"]) for q in ref]
            item["boxes"].append(dict(native=cand,matched_exact_detector=len(exact)==1,mask_pixels=int(mask.sum()),mask_sha=v.sha(mask.tobytes()),
                 legal=metrics,dominant_mask_semantic=top,request_match=[h==q["request"] for h,q in zip(hashes,ref)]))
        records.append(item)
    v.dump(out/"instance_truth.json",dict(arm=arm["arm"],scene=ident["scene"],row=ident["row_index"],sampled_steps=sorted(times),legal=legal,
           origin="All four sensor tensors bitwise bound for entire natural arm before semantic attribution. Actual captured YOLO and review labels, segmented with deployed MobileSAM; only matching reconstructed exact request can directly bind Qwen to that mask. No Qwen request sent.",
           records=records))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--attempt",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--gpu",type=int,default=2)
    p.add_argument("--yolo-port",type=int,default=17661);p.add_argument("--sam-port",type=int,default=17662)
    a=p.parse_args()
    runtime=replay.read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,runtime["paths"])]
    import cv2,habitat_sim,magnum,numpy,requests
    from habitat.tasks.nav.nav import EpisodicCompassSensor,EpisodicGPSSensor,HeadingSensor
    import probe_semantic_windows as sem
    from vlfm.vlm import server_wrapper as wire
    v.np,v.cv2,v.hs,v.requests,v.sem,v.wire=numpy,cv2,habitat_sim,requests,sem,wire
    replay.mn,replay.HeadingSensor,replay.EpisodicCompassSensor,replay.EpisodicGPSSensor=magnum,HeadingSensor,EpisodicCompassSensor,EpisodicGPSSensor
    api_file=v.RESEARCH/"experiments/aa_wave1_20261203_01/runtime/vlfm/vlm/openai_api.py"
    spec=importlib.util.spec_from_file_location("deployed_review_api",api_file);a.api=importlib.util.module_from_spec(spec);spec.loader.exec_module(a.api)
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True,exist_ok=False);a.man=replay.read(a.manifest)
    v.dump(a.out/"protocol.json",dict(attempts=list(map(str,a.attempt)),manifest=v.sha(a.manifest.read_bytes()),api=v.sha(api_file.read_bytes()),
           commit=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip()))
    for att in a.attempt:main(a,att,a.out/att.parent.name)
