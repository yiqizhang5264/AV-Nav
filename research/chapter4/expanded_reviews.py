"""Prespecified, identity-blind panel of original single-contour Qwen calls on fit data."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import re
import shutil
import time
from types import SimpleNamespace

import cv2
import numpy as np
import requests
from masked_view_updates import digest,dump,require


HELPER_SHA="29f59a03d346d762754a709ccb3c1a47a9220ddb5472e25db56fc37a53b51225"
WIRE_SHA="cbc78100fa58fa0bafeb281d7423d4f53d8da7be406e9d9249fe51d0cf2ed528"


def load_helper(path,name,sha):
    require(digest(path.read_bytes())==sha,"changed helper: "+str(path))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def select_panel(source,pairs):
    """Selection reads geometry-based method outputs, detector score and commands only."""
    panel=defaultdict(set)
    selected=set()
    for r in pairs:
        key,arm=r["row_sha256"],r["arm"]
        if arm=="stay" or not r["endpoint_achieved"] or r["signal"]=="same_observation":
            continue
        for method,out in r["methods"].items():
            idx=out["endpoint_index"]
            if idx is not None:
                panel[(key,arm,idx)].add("referral_"+method)
                selected.add(key)
        if any(o["action"]=="already_eligible" for o in r["methods"].values()):
            panel[(key,arm,0)].add("prior_high_repeat")
            selected.add(key)
    for key in sorted(selected):
        case=source[key]
        box=case["branches"]["stay"]["detections"][0]["xyxy"]
        center_turn="left" if (box[0]+box[2])/2<=320 else "right"
        for role,arm in (("source","stay"),("direct_control","forward"),("fixed_control",center_turn)):
            panel[(key,arm,0)].add(role)
    # Source first facilitates independent sequential cost accounting; ordering
    # within strata uses only immutable row hash and branch name.
    return [dict(row_sha256=key,arm=arm,box_index=index,roles=sorted(roles)) for (key,arm,index),roles
            in sorted(panel.items(),key=lambda item:(item[0][0],item[0][1]!="stay",item[0][1],item[0][2]))]


def queue_idle(http,endpoint):
    resp=http.get(endpoint.removesuffix("/v1")+"/metrics",timeout=(5,15));resp.raise_for_status()
    parsed={k:[] for k in ("running","waiting")}
    for line in resp.text.splitlines():
        m=re.match(r"^vllm:num_requests_(running|waiting)(?:\{[^}]*\})?\s+([.\deE+-]+)$",line)
        if m:parsed[m[1]].append(float(m[2]))
    require(all(parsed.values()),"unrecognized vLLM queue metrics")
    return not any(value for vs in parsed.values() for value in vs)


class NativeTransport:
    def __init__(self,helper,parser,endpoint,cache,cache_sources,lock,catalog):
        self.helper=helper;self.lock=lock;self.catalog=catalog;self.cache=cache;self.sources=cache_sources
        self.runner=None if catalog else helper.SerialCalls(endpoint,cache,parser)
        self.last=None

    def create(self,**kwargs):
        native=self.helper
        body=kwargs.copy();body.update(body.pop("extra_body",{}))
        key=digest(json.dumps([native.REVISION,native.API_SHA,native.POLICY_SHA,body],sort_keys=True).encode())
        own=self.cache/(key+".json")
        found=next((p/(key+".json") for p in [self.cache,*self.sources] if (p/(key+".json")).is_file()),None)
        if found:
            raw=json.loads(found.read_bytes())
            require(raw["request_sha256"]==key and raw["prompt_sha256"]==digest(body["messages"][0]["content"][0]["text"].encode()),
                    "invalid cached original response")
        if self.catalog:
            self.last=dict(request_sha256=key,cache_available=bool(found))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])
        if found:
            if found!=own and not own.exists():shutil.copyfile(found,own)
            response=self.runner.create(**kwargs)
            self.last=dict(self.runner.last,wait_for_idle_s=0.,cache_origin=str(found))
            return response
        wait_start=time.monotonic()
        import fcntl
        while True:
            # All offline callers share this lock. If any online request is
            # running or waiting, relinquish it before retrying.
            with self.lock.open("a+") as hold:
                fcntl.flock(hold.fileno(),fcntl.LOCK_EX)
                if queue_idle(self.runner.http,self.runner.endpoint):
                    waited=time.monotonic()-wait_start
                    response=self.runner.create(**kwargs)
                    self.last=dict(self.runner.last,wait_for_idle_s=waited,cache_origin=None)
                    return response
            time.sleep(1.)


def endpoint(entry,tr,root,reviewer,transport,alias,wire,sam_port,out,catalog):
    name,idx=entry["arm"],entry["box_index"]
    ep=tr["branches"][name];dets=ep["detections"]
    info=dict(**entry,scene=tr["scene"],row_index=tr["row_index"],category=tr["category"],
              achieved=ep["achieved"],rgb_sha256=ep["rgb_sha256"],status="no_endpoint_box")
    if not dets:
        return info
    require(idx<len(dets),"missing recorded box")
    folder=root/(tr["scene"]+"_"+str(tr["row_index"]))
    rgb=cv2.cvtColor(cv2.imread(str(folder/(name+".png"))),cv2.COLOR_BGR2RGB)
    require(digest(rgb.tobytes())==ep["rgb_sha256"],"RGB mismatch")
    box=dets[idx];info.update(score=box["confidence"],bbox=box["xyxy"])
    if idx==0:
        with np.load(folder/(name+".npz"),allow_pickle=False) as snap: mask=snap["predicted_mask"].astype(np.uint8)
        origin="archived"
    else:
        # The collector saved all boxes but only the top mask. Recreate other
        # same-frame masks with its identical service encoding; flag provenance.
        if catalog:
            return dict(info,status="requires_lower_mask",request_sha256=None)
        mp=out/"masks"/(entry["row_sha256"]+"_"+name+"_"+str(idx)+".npz")
        if mp.exists():
            with np.load(mp,allow_pickle=False) as f:mask=f["mask"]
        else:
            rgb_encoded=wire.image_to_str(rgb,quality=90)
            http=transport.runner.http
            response=http.post(f"http://127.0.0.1:{sam_port}/mobile_sam",
                               json=dict(image=rgb_encoded,bbox=box["xyxy"]),timeout=(5,90))
            response.raise_for_status()
            mask=wire.str_to_bool_arr(response.json()["cropped_mask"],rgb.shape[:2]).astype(np.uint8)
            np.savez_compressed(mp,mask=mask)
        origin="regenerated_lower_box"
    info.update(mask_origin=origin,mask_pixels=int(mask.sum()),mask_sha256=digest(mask.tobytes()))
    if not mask.any():return dict(info,status="empty_mask")
    edges,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    contour=cv2.drawContours(rgb.copy(),edges,-1,(255,0,0),2)
    reviewer.detection_refinement(contour,alias)
    return dict(info,status="catalogued" if catalog else "reviewed",**transport.last)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("source","analysis","out","deployment","helper","lock"):
        ap.add_argument("--"+k,required=True,type=Path)
    ap.add_argument("--cache",type=Path,nargs="*",default=[])
    ap.add_argument("--port",type=int,default=17660)
    ap.add_argument("--sam-port",type=int,default=17662)
    ap.add_argument("--catalog",action="store_true")
    ap.add_argument("--case-traces",action="store_true",
                    help="Retrospective audit of every view/box of every GT-identified same-instance weak crossing.")
    args=ap.parse_args()
    proto=json.loads((args.source/"protocol.json").read_bytes())
    raw=(args.source/"outcomes.jsonl").read_bytes()
    trials={r["row_sha256"]:r for r in map(json.loads,raw.splitlines())}
    require(len(trials)==json.loads((args.source/"complete.json").read_bytes())["n"]==len(proto["samples"]),"source incomplete")
    summary=json.loads((args.analysis/"summary.json").read_bytes())
    require(summary["dataset_hash"]==digest(raw),"mismatched two-route data")
    pairs=[json.loads(x) for x in (args.analysis/"pairs.jsonl").read_bytes().splitlines()]
    if args.case_traces:
        keys=sorted({r["row_sha256"] for r in pairs if r["oracle_same_source_crossing"]})
        selected=[dict(row_sha256=k,arm=arm,box_index=idx,roles=["case_trace"])
                  for k in keys for arm,branch in trials[k]["branches"].items()
                  for idx in range(max(1,len(branch["detections"])))]
        rules="Retrospective case demonstration: all prefixes with any real same-instance weak-to-strong crossing; every arm/box, including unreached and absent. No efficacy estimate."
    else:
        selected=select_panel(trials,pairs)
        rules="All union-of-referrals and repeated eligible top boxes, with same-source stay, forward and fixed-centering controls; no labels in selection."
    frozen=dict(source_sha256=digest(raw),pairs_sha256=digest((args.analysis/"pairs.jsonl").read_bytes()),
                rules=rules,
                eligible_prefixes=len({r["row_sha256"] for r in selected}),candidate_records=selected)
    if args.catalog:
        args.out.mkdir(parents=True,exist_ok=False)
        for sub in ("requests","masks","reviews"): (args.out/sub).mkdir()
        dump(args.out/"frozen_panel.json",frozen)
    else:
        require(json.loads((args.out/"frozen_panel.json").read_bytes())==frozen,"frozen panel mismatch")
    helper=load_helper(args.helper,"native_qwen_helper",HELPER_SHA)
    wire=load_helper(args.deployment/"vlm/server_wrapper.py","native_service_wire",WIRE_SHA)
    reviewer,parser=helper.native(args.deployment)
    transport=NativeTransport(helper,parser,f"http://127.0.0.1:{args.port}/v1",args.out/"requests",args.cache,args.lock,args.catalog)
    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=transport))
    reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    rows=[]
    for index,entry in enumerate(selected):
        path=args.out/"reviews"/f"{index:05d}.json"
        if not args.catalog and path.exists():
            r=json.loads(path.read_bytes())
            require(all(r[k]==entry[k] for k in entry),"resume prefix mismatch")
        else:
            tr=trials[entry["row_sha256"]]
            r=endpoint(entry,tr,args.source,reviewer,transport,proto["aliases"][tr["category"]],
                       wire,args.sam_port,args.out,args.catalog)
            if not args.catalog:dump(path,r)
        rows.append(r)
    if args.catalog:
        dump(args.out/"catalog.json",dict(prefixes=frozen["eligible_prefixes"],n=len(rows),
             status=Counter(r["status"] for r in rows),available_hashes=sum(bool(r.get("cache_available")) for r in rows),
             unique_expected=len({r["request_sha256"] for r in rows if r.get("request_sha256")})))
    else:
        done=[r for r in rows if r["status"]=="reviewed"]
        dump(args.out/"completed.json",dict(n=len(rows),unique_answers=len({r["request_sha256"] for r in done}),
            cache_hits=sum(bool(r["cached"]) for r in done),status=Counter(r["status"] for r in rows),
            median_uncached_latency_s=float(np.median([r["original_call_latency_s"] for r in done if not r["cached"]]))
                 if any(not r["cached"] for r in done) else None,
            total_wait_for_idle_s=sum(r["wait_for_idle_s"] for r in done)))
    print("catalogue" if args.catalog else "complete",len(rows),"records",frozen["eligible_prefixes"],"prefixes")


if __name__=="__main__":
    main()
