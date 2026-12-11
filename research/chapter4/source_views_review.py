"""Run the deployed single-contour Qwen question on frozen observation branches.

This is an endpoint diagnostic. No policy states, approach actions or STOP scores
are inferred from a review. Oracle annotations label the six-plan cohort after
eligibility is fixed. A separately marked crossing subset is selected with GT.
"""
import argparse
import ast
import base64
import hashlib
import json
import os
import platform
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import requests


MODEL="Qwen/Qwen3.5-9B"
REVISION="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
API_SHA="6932dbfcd7de23c0ff649a3df8b9a0e64ba516e8c0a70b0e8afe022abb10217c"
POLICY_SHA="c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d"
CORE=("stay","left","right","forward","diagonal_left","diagonal_right")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def record(path, data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def native(root):
    import cv2
    api=root/"vlm/openai_api.py"
    policy=root/"policy/base_objectnav_policy.py"
    for p,expected in [(api,API_SHA),(policy,POLICY_SHA)]:
        if sha(p.read_bytes())!=expected:
            raise ValueError("Unrecognized deployment code hash: "+str(p))
    # Load the unchanged native methods, supplying a serial HTTP transport.
    cls=next(n for n in ast.parse(api.read_bytes()).body if isinstance(n,ast.ClassDef) and n.name=="OpenAI_API")
    parser=next(n for n in ast.parse(policy.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=="parse_vqa_binary_answer")
    env=dict(base64=base64,cv2=cv2,os=os,re=re)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(api),"exec"),env)
    exec(compile(ast.Module(body=[parser],type_ignores=[]),str(policy),"exec"),env)
    klass=env["OpenAI_API"]
    return klass.__new__(klass),env["parse_vqa_binary_answer"]


class SerialCalls:
    def __init__(self, endpoint, cache, parser):
        self.http=requests.Session()
        self.http.trust_env=False
        self.endpoint=endpoint
        self.parser=parser
        self.cache=cache
        response=self.http.get(endpoint+"/models",timeout=(5,20))
        response.raise_for_status()
        self.model=next(x for x in response.json()["data"] if x["id"]==MODEL and REVISION in x["root"])

    def create(self, **kwargs):
        body=kwargs.copy()
        body.update(body.pop("extra_body",{}))
        if body.get("chat_template_kwargs")!={"enable_thinking":False}:
            raise ValueError("Unexpected thinking setting")
        prompt,jpeg=body["messages"][0]["content"]
        jpeg_bytes=base64.b64decode(jpeg["image_url"]["url"].split(",",1)[1])
        prompt_text=prompt["text"]
        key=sha(json.dumps([REVISION,API_SHA,POLICY_SHA,body],sort_keys=True).encode())
        path=self.cache/(key+".json")
        used_cache=path.exists()
        if not used_cache:
            tic=time.monotonic()
            for attempt in range(3):
                try:
                    rsp=self.http.post(self.endpoint+"/chat/completions",json=body,timeout=(5,240))
                    rsp.raise_for_status()
                    response=rsp.json()
                    break
                except requests.RequestException:
                    if attempt==2:
                        raise
                    time.sleep(2**attempt)
            elapsed=time.monotonic()-tic
            answer=response["choices"][0]["message"]["content"]
            try:
                verdict=self.parser(answer)
                ok=True
            except ValueError:
                verdict,ok="no",False
            obj=dict(request_sha256=key,jpeg_sha256=sha(jpeg_bytes),prompt_sha256=sha(prompt_text.encode()),
                     prompt=prompt_text,raw_output=answer,parsed=verdict,parse_ok=ok,
                     latency_s=elapsed,n_attempts=attempt+1,model=response.get("model"),
                     finish_reason=response["choices"][0].get("finish_reason"),usage=response.get("usage"))
            record(path,obj)
            time.sleep(.15)
        else:
            obj=json.loads(path.read_text())
        self.last=dict(request_sha256=key,cached=used_cache,parsed=obj["parsed"],parse_ok=obj["parse_ok"],
                       original_call_latency_s=obj["latency_s"],jpeg_sha256=obj["jpeg_sha256"],
                       prompt_sha256=obj["prompt_sha256"],raw_record=str(path))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=obj["raw_output"]))])


def identity(det):
    gt=det.get("gt",[]) if det else []
    if not gt:
        return None,0.
    best=max(gt,key=lambda g:g["mask_iou"])
    return (best["instance"] if best["mask_iou"]>=.5 else None),best["mask_iou"]


def load(root, manifest, fold):
    proto=json.loads((root/"protocol.json").read_text())
    if proto["folds"]!=[fold] or proto["manifest_sha256"]!=sha(manifest.read_bytes()):
        raise ValueError("Observation provenance differs from the sealed fold")
    expected={r["row_sha256"] for r in json.loads(manifest.read_bytes())["pilot"] if r["fold"]==fold}
    observed=[json.loads(s) for s in (root/"outcomes.jsonl").read_text().splitlines()]
    if len(observed)!=len(expected) or {r["row_sha256"] for r in observed}!=expected:
        raise ValueError("Incomplete observation fold")
    return proto,observed


def endpoint(root, fold, ep, name, reviewer, transport, alias, selection):
    import cv2
    import numpy as np
    out=dict(fold=fold,study=selection,scene=ep["scene"],row_index=ep["row_index"],
             row_sha256=ep["row_sha256"],category=ep["category"],object_phrase=alias,
             branch=name,source_acquired=ep["acquired"],input_root=str(root))
    if not ep["acquired"]:
        return dict(out,status="no_source_trigger")
    b=ep["branches"][name]
    stay=ep["branches"]["stay"]["detections"]
    source_id,source_iou=identity(stay[0] if stay else None)
    out.update(achieved=b["achieved"],source_legal_instance=source_id,source_iou=source_iou,
               source_first_box_confidence=stay[0]["confidence"] if stay else None,
               legal_pixels=b["legal_pixels"],endpoint_box_count=len(b["detections"]))
    if not b["detections"]:
        return dict(out,status="no_endpoint_box")
    first=b["detections"][0]
    conf=first["confidence"]
    endpoint_id,best_iou=identity(first)
    obj=root/(ep["scene"]+"_"+str(ep["row_index"]))
    image=obj/(name+".png")
    snapshot=obj/(name+".npz")
    rgb=cv2.cvtColor(cv2.imread(str(image)),cv2.COLOR_BGR2RGB)
    with np.load(snapshot) as archive:
        mask=archive["predicted_mask"].astype(np.uint8)
    if rgb.shape!=(480,640,3) or mask.shape!=(480,640) or sha(rgb.tobytes())!=b["rgb_sha256"]:
        raise ValueError("Snapshot identity mismatch")
    out.update(rgb_sha256=sha(rgb.tobytes()),mask_sha256=sha(mask.tobytes()),mask_pixels=int(mask.sum()),
               rgb_path=str(image),mask_path=str(snapshot),box=first["xyxy"],confidence=conf,
               confidence_group="at_or_above_080" if conf>=.8 else "forced_below_080",
               endpoint_legal_instance=endpoint_id,best_legal_iou=best_iou,
               legal_overlap_class="matched_iou_050" if endpoint_id is not None else
                  "partial_overlap" if best_iou>0 else "zero_overlap",
               same_source_legal=None if source_id is None else endpoint_id==source_id)
    if not mask.any():
        return dict(out,status="empty_mask")
    edges,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    contour=cv2.drawContours(rgb.copy(),edges,-1,(255,0,0),2)
    out["annotated_rgb_sha256"]=sha(contour.tobytes())
    tic=time.monotonic()
    reviewer.detection_refinement(contour,alias)
    return dict(out,status="reviewed",total_s=time.monotonic()-tic,**transport.last)


def crossings(ep):
    if not ep["acquired"]:
        return []
    stay=ep["branches"]["stay"]["detections"]
    if not stay or stay[0]["confidence"]>=.8:
        return []
    src,_=identity(stay[0])
    if src is None:
        return []
    found=[]
    for name,b in ep["branches"].items():
        if name in CORE or not b["detections"] or not b["achieved"]:
            continue
        first=b["detections"][0]
        got,_=identity(first)
        if first["confidence"]>=.8 and got==src:
            found.append(name)
    return found


def summarize(rows):
    agg={}
    for fold in ("fit","development"):
        selected=[r for r in rows if r["fold"]==fold and r["study"]=="complete_six_plans"]
        reviewed=[r for r in selected if r["status"]=="reviewed"]
        groups={}
        for band in ("at_or_above_080","forced_below_080"):
            use=[r for r in reviewed if r["confidence_group"]==band]
            yes=[r for r in use if r["parsed"]=="yes"]
            groups[band]=dict(reviewed=len(use),yes=len(yes),no=len(use)-len(yes),
                failed_parse=sum(not r["parse_ok"] for r in use),
                yes_legal_iou_050=sum(r["endpoint_legal_instance"] is not None for r in yes),
                yes_zero_legal_overlap=sum(r["best_legal_iou"]==0 for r in yes),
                yes_no_visible_legal_pixels=sum(max(r["legal_pixels"].values(),default=0)==0 for r in yes),
                yes_partial_overlap=sum(0<r["best_legal_iou"]<.5 for r in yes),
                confirmed_same_source=sum(r["same_source_legal"] is True for r in yes),
                yes_source_unresolved=sum(r["same_source_legal"] is None for r in yes),
                no_on_legal_iou_050=sum(r["parsed"]=="no" and r["endpoint_legal_instance"] is not None for r in use),
                achieved_branches=sum(r["achieved"] for r in use))
        agg[fold]=dict(registered_decision_branches=len(selected),episodes=len({r["row_sha256"] for r in selected}),
            status=Counter(r["status"] for r in selected),not_achieved=sum(r.get("achieved") is False for r in selected),
            confidence_groups=groups,unique_reviewed_requests=len({r["request_sha256"] for r in reviewed}))
    subset=[r for r in rows if r["study"]=="gt_selected_new_crossing"]
    return dict(folds=agg,extended_matched_controls_and_crossings=[{k:r.get(k) for k in
        ("fold","scene","row_index","category","branch","status","confidence","source_legal_instance",
         "endpoint_legal_instance","same_source_legal","parsed","request_sha256","eligible_crossing_branches")}
         for r in subset])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("fit","development","extended-fit","extended-development","manifest","deployment","service-record","out"):
        p.add_argument("--"+arg,required=True,type=Path)
    p.add_argument("--port",type=int,default=17660)
    args=p.parse_args()
    root=args.out
    protocol=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        source_api_sha256=API_SHA,source_policy_sha256=POLICY_SHA,model=MODEL,revision=REVISION,
        native_contour="RETR_TREE CHAIN_APPROX_SIMPLE RED RGB(255,0,0) width2. Original RGB and stored highest-confidence MobileSAM mask.",
        confidence_rule="0.80 separates threshold-eligible and forced observations. State-dependent native calling, multi-box choice, point cloud transfer and STOP are not replayed.",
        eligibility="For sealed fit32 and dev16, include six intended options even without a source cue. Query measured top boxes independently of ground truth. Separately inspect all achieved NEW options crossing <.80 to >=.80 with source and endpoint matching the same legal instance at mask IoU>=.50, plus stay and directly forward controls.",
        hostname=platform.node(),endpoint=f"http://127.0.0.1:{args.port}/v1",
        input_sha256={str(p):sha(p.read_bytes()) for p in [args.manifest,args.service_record/"ready.json",
            args.service_record/"plan.json",*[a/file for a in (args.fit,args.development,args.extended_fit,
                args.extended_development) for file in ("outcomes.jsonl","protocol.json")]]})
    native_review,parser=native(args.deployment)
    sources=[("fit",args.fit,False),("development",args.development,False),
             ("fit",args.extended_fit,True),("development",args.extended_development,True)]
    prepared=[(fold,src,ext,*load(src,args.manifest,fold)) for fold,src,ext in sources]
    root.mkdir(exist_ok=False)
    (root/"requests").mkdir()
    transport=SerialCalls(protocol["endpoint"],root/"requests",parser)
    native_review.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=transport))
    native_review.model=MODEL
    native_review.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    record(root/"protocol.json",dict(protocol,service_model=transport.model))
    rows=[]
    with (root/"reviews.jsonl").open("x",encoding="utf-8",buffering=1) as f:
        for fold,src,ext,origin,episodes in prepared:
            for ep in episodes:
                crossing=crossings(ep) if ext else []
                options=(["stay","forward"]+crossing if crossing else []) if ext else CORE
                for option in options:
                    row=endpoint(src,fold,ep,option,native_review,transport,origin["aliases"][ep["category"]],
                                 "gt_selected_new_crossing" if ext else "complete_six_plans")
                    if ext:
                        row["eligible_crossing_branches"]=crossing
                    rows.append(row)
                    f.write(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
                print(fold,ep["row_index"],len(options),len(rows),flush=True)
    record(root/"summary.json",summarize(rows))


if __name__=="__main__":
    main()
