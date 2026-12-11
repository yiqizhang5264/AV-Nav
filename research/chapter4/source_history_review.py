"""Frozen, episode-level paired same-input-cost test of historical RGB-D evidence."""
import argparse
import base64
import hashlib
import json
import math
import fcntl
import re
import subprocess
import time
from collections import Counter,defaultdict
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import requests
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from source_views_review import MODEL, REVISION, CORE, native, sha, record


def suffix():
    return ("A single canvas contains two full-size images from the same scene side by side. "
            "The red contours mark the two proposals. Judge the red-outlined object in the RIGHT image. "
            "Use information from the LEFT image "
            "only if both proposals are the same physical object. Keep the category criteria of the "
            "preceding question. If identity or category cannot be established from these observations "
            "use uncertain. Output the two JSON fields same and target with a value of yes, no or uncertain.")


def appearance_only(native_prompt):
    lines=[s.strip() for s in native_prompt.strip().splitlines()]
    first=re.sub(r'please answer yes or no\.?','',lines[0],flags=re.I)
    rules=[s for s in lines[1:] if re.match(r'^[1-9]\.',s)
           and not any(k in s.lower() for k in ('reasoning','formulation','only output'))]
    return "\n".join([first]+rules)


@contextmanager
def scheduled(http,endpoint,lock):
    with lock.open("a+") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:
            while True:
                stats=http.get(endpoint.rsplit("/v1",1)[0]+"/metrics",timeout=(4,15))
                stats.raise_for_status()
                probes=re.findall(r'(?m)^vllm:num_requests_(?:waiting|running)(?:\{[^\n]*\})?\s+([0-9eE+.-]+)',stats.text)
                if not probes:
                    raise RuntimeError("Could not read the shared Qwen scheduler load")
                if not any(float(x)>0 for x in probes):
                    break
                time.sleep(1.2)
            yield
        finally:
            fcntl.flock(handle,fcntl.LOCK_UN)


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def measured_cloud(root, ep, branch, row):
    meta=ep["branches"][branch]
    file=root/(ep["scene"]+"_"+str(ep["row_index"]))/(branch+".npz")
    with np.load(file) as s:
        depth=s["depth"]
        mask=s["predicted_mask"].astype(bool)
    v,u=np.nonzero(mask & np.isfinite(depth) & (depth>=.5) & (depth<=5))
    if len(u)<24:
        return None
    indices=np.linspace(0,len(u)-1,min(len(u),2048),dtype=int)
    u,v=u[indices],v[indices]
    z=depth[v,u]
    f=320/math.tan(math.radians(79/2))
    cam=np.column_stack(((u-320)*z/f,(240-v)*z/f,-z))
    base_turns=ep["prefix"][-1]["right_turns"]
    yaw=-30*base_turns + 30*(meta["commands"].count(2)-meta["commands"].count(3))
    orientation=Rotation.from_quat(row["start_rotation"])*Rotation.from_euler("y",yaw,degrees=True)
    return orientation.apply(cam)+np.array(meta["body_world"])+[0,.88,0]


def overlap(a,b):
    if a is None or b is None:
        return 0.,0.
    # A single shared cluster is insufficient unless points from each mask match.
    ab=float(np.mean(cKDTree(b).query(a)[0]<=.10))
    ba=float(np.mean(cKDTree(a).query(b)[0]<=.10))
    return ab,ba


def freeze_pairs(root, manifest, fold):
    prior={r["row_sha256"]:r for r in json.loads(manifest.read_text())["pilot"] if r["fold"]==fold}
    protocol=json.loads((root/"protocol.json").read_text())
    if protocol["folds"]!=[fold] or protocol["manifest_sha256"]!=sha(manifest.read_bytes()):
        raise ValueError("Observation prefix does not match registration")
    observed=read_jsonl(root/"outcomes.jsonl")
    if set(prior)!={ep["row_sha256"] for ep in observed} or len(prior)!=len(observed):
        raise ValueError("Missing or repeated episode")
    selected=[]
    den=[]
    for ep in observed:
        uid=ep["row_sha256"]
        elig=Counter()
        picked={}
        if ep["acquired"]:
            base=ep["branches"]["stay"]
            a=measured_cloud(root,ep,"stay",prior[uid])
            for k in CORE[1:]:
                end=ep["branches"][k]
                if not end["achieved"] or not end["detections"] or end["rgb_sha256"]==base["rgb_sha256"]:
                    continue
                b=measured_cloud(root,ep,k,prior[uid])
                x,y=overlap(a,b)
                delta=float(np.linalg.norm(np.array(base["body_world"])-end["body_world"]))
                linked=min(x,y)>=.10 and max(x,y)>=.30
                novel=(1-y)>=.10
                label="linked_complementary" if linked and novel else "linked_low_novelty" if linked else "unresolved_link"
                elig[label]+=1
                # Preselection depends only on measured geometry, action cost and fixed branch name.
                item=dict(row_sha256=uid,scene=ep["scene"],row_index=ep["row_index"],category=ep["category"],
                          branch=k,stratum=label,source_supported=x,endpoint_supported=y,
                          endpoint_new_fraction=1-y,actual_translation_m=delta,cost=len(end["commands"]))
                score=(-int(a is not None and b is not None),-(1-y),len(end["commands"]),k)
                if label not in picked or score<picked[label][0]:
                    picked[label]=(score,item)
        main=picked.get("linked_complementary") or picked.get("linked_low_novelty")
        if main:
            selected.append(main[1])
        if "unresolved_link" in picked:
            selected.append(picked["unresolved_link"][1])
        den.append(dict(uid=uid,cue=ep["acquired"],n_eligible_by_stratum=elig,
                        n_selected=int(bool(main))+int("unresolved_link" in picked)))
    return selected,den,protocol["aliases"]


def annotated_image(root,row,branch,reference,reviewer):
    base=root/(row["scene"]+"_"+str(row["row_index"]))
    rgb=cv2.cvtColor(cv2.imread(str(base/(branch+".png"))),cv2.COLOR_BGR2RGB)
    with np.load(base/(branch+".npz")) as arch:
        mask=arch["predicted_mask"].astype(np.uint8)
    edges,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    image=cv2.drawContours(rgb.copy(),edges,-1,(255,0,0),2)
    if sha(image.tobytes())!=reference["annotated_rgb_sha256"]:
        raise ValueError("Overlay differs from native single-view run")
    jpeg=reviewer.encode_image_from_array(image)
    if sha(base64.b64decode(jpeg))!=reference["jpeg_sha256"]:
        raise ValueError("JPEG differs from native encoding")
    return jpeg,image


def ask(http,endpoint,outdir,prompt,images,arm,native_defaults,lock,reuse_native):
    content=[dict(type="text",text=prompt)]+[dict(type="image_url",image_url={
        "url":"data:image/jpeg;base64,"+image}) for image in images]
    wire=dict(model=MODEL,chat_template_kwargs=dict(enable_thinking=False),
              messages=[dict(role="user",content=content)])
    if not native_defaults:
        props={k:{"type":"string","enum":["yes","no","uncertain"]} for k in ("same","target")}
        schema=dict(type="object",properties=props,required=["same","target"],additionalProperties=False)
        wire.update(temperature=0,max_tokens=96,response_format=dict(type="json_schema",
                    json_schema=dict(name="paired_verification",strict=True,schema=schema)))
    key=sha(json.dumps(wire,sort_keys=True).encode())
    fp=outdir/(key+".json")
    prior=(reuse_native/(key+".json")) if reuse_native and native_defaults else None
    if prior is not None and prior.is_file() and not fp.exists():
        saved=json.loads(prior.read_text())
        if saved.get("request_sha256")!=key:
            raise ValueError("Wrong native repeat provenance")
        record(fp,dict(saved,reused_from=str(prior)))
    if not fp.exists():
        start=time.monotonic()
        for attempt in range(3):
            try:
                with scheduled(http,endpoint,lock):
                    res=http.post(endpoint+"/chat/completions",json=wire,timeout=(5,240))
                res.raise_for_status()
                result=res.json()
                break
            except requests.RequestException:
                if attempt==2:
                    raise
                time.sleep(2**attempt)
        dt=time.monotonic()-start
        answer=result["choices"][0]["message"]["content"]
        record(fp,dict(request_sha256=key,first_arm=arm,text=prompt,raw_output=answer,
                       image_hashes=[sha(base64.b64decode(i)) for i in images],
                       latency_s=dt,usage=result.get("usage",{}),finish_reason=result["choices"][0]["finish_reason"],
                       temperature="native-default" if native_defaults else 0,
                       max_tokens="native-default" if native_defaults else 96,n_attempts=attempt+1))
        time.sleep(.15)
    raw=json.loads(fp.read_text())
    return dict(request_sha256=key,latency_s=raw["latency_s"],usage=raw["usage"],raw=raw["raw_output"])


def response(raw,parser,native_defaults):
    if native_defaults:
        try:
            return dict(target=parser(raw),same="unmeasured",parse_ok=True)
        except ValueError:
            return dict(target="uncertain",same="unmeasured",parse_ok=False)
    try:
        value=json.loads(raw)
        if set(value)!={"same","target"} or not all(w in ("yes","no","uncertain") for w in value.values()):
            raise ValueError("Unrecognized fields")
        return dict(value,parse_ok=True)
    except (ValueError,TypeError):
        return dict(target="uncertain",same="uncertain",parse_ok=False)


def evaluate(frozen,refs):
    groups=defaultdict(list)
    for row in frozen:
        a=refs[(row["row_sha256"],"stay")]
        b=refs[(row["row_sha256"],row["branch"])]
        target=True if b["best_legal_iou"]>=.5 else False if b["best_legal_iou"]==0 else None
        same=(a["endpoint_legal_instance"]==b["endpoint_legal_instance"]
              if a["endpoint_legal_instance"] is not None and b["endpoint_legal_instance"] is not None else None)
        groups[row["stratum"]].append((row,target,same))
    summary={}
    for name,items in groups.items():
        d=dict(n=len(items),episodes=len({r["row_sha256"] for r,_,_ in items}),arms={})
        for arm in ("native_single","native_repeat","native_two_single_unanimity","repeat_endpoint","real_history"):
            count=Counter()
            for r,t,same in items:
                v=r[arm]["target"]
                count["answer_"+v]+=1
                if t is None:
                    count["truth_partial_iou"]+=1
                else:
                    count[("legal_" if t else "zero_overlap_")+v]+=1
                if same is not None:
                    count["legal_same_expected_"+str(same)]+=1
                    count["legal_same_answer_"+r[arm]["same"]]+=1
            d["arms"][arm]=count
        effect=Counter()
        for r,t,_ in items:
            x,y=r["repeat_endpoint"]["target"],r["real_history"]["target"]
            effect[x+"_to_"+y]+=1
            if t is not None:
                truth="yes" if t else "no"
                if x!=truth and y==truth: effect["improved_correct"]+=1
                if x==truth and y!=truth: effect["lost_correct"]+=1
            if r["native_single"]["target"]!=r["native_repeat"]["target"]:
                effect["native_single_changed"]+=1
            if r["repeat_endpoint"].get("usage",{}).get("prompt_tokens")!=r["real_history"].get("usage",{}).get("prompt_tokens"):
                effect["prompt_token_count_differs"]+=1
        d["paired"]=effect
        summary[name]=d
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","single","observations","deployment","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--fold",choices=["fit","development"],required=True)
    p.add_argument("--fit-audit",type=Path)
    p.add_argument("--same-pair-registration",type=Path,help="Assert identical episode pairing if the transport changed")
    p.add_argument("--reuse-native",type=Path,help="Reuse prior identical native repeat request bytes")
    p.add_argument("--lock",type=Path,required=True,help="Shared offline Qwen request lock")
    p.add_argument("--port",type=int,default=17660)
    a=p.parse_args()
    if a.fold=="development" and (not a.fit_audit or not a.fit_audit.is_file()):
        raise ValueError("Complete the frozen fit audit before the development run")
    pairs,den,aliases=freeze_pairs(a.observations,a.manifest,a.fold)
    if a.same_pair_registration:
        old=json.loads(a.same_pair_registration.read_text())
        if old["pairs"]!=pairs or old["denominator"]!=den:
            raise ValueError("Registered input pairs changed")
    a.out.mkdir(exist_ok=False)
    cache=a.out/"requests"
    cache.mkdir()
    record(a.out/"frozen_pairs.json",dict(fold=a.fold,denominator=den,pairs=pairs,
        roi="real RGB-D surfaces within 0.10m; bidirectional overlap min>=.10 max>=.30; endpoint novelty>=.10",
        primary="Select at most one linked pair per episode, preferring complementary. Disjoint supplementary unresolved-link stratum (one per episode).",
        code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        manifest_sha256=sha(a.manifest.read_bytes()),observation_sha256=sha((a.observations/"outcomes.jsonl").read_bytes()),
        single_sha256=sha((a.single/"reviews.jsonl").read_bytes()),fixed_suffix=suffix(),
        wire="Source and endpoint RGB contours concatenated as 1280x480 without resizing prior to native JPEG encoding; separate image messages were rejected by the shared one-image server limit.",
        fit_audit_sha256=sha(a.fit_audit.read_bytes()) if a.fit_audit else None))
    refs={(r["row_sha256"],r["branch"]):r for r in read_jsonl(a.single/"reviews.jsonl")
          if r["fold"]==a.fold and r["study"]=="complete_six_plans" and r["status"]=="reviewed"}
    reviewer,parser=native(a.deployment)
    http=requests.Session()
    http.trust_env=False
    endpt=f"http://127.0.0.1:{a.port}/v1"
    rs=http.get(endpt+"/models",timeout=(5,20)); rs.raise_for_status()
    model=next(x for x in rs.json()["data"] if x["id"]==MODEL and REVISION in x["root"])
    record(a.out/"service.json",model)
    results=[]
    with (a.out/"outcomes.jsonl").open("x",encoding="utf-8",buffering=1) as stream:
        for row in pairs:
            uid=row["row_sha256"]
            first,last=refs[(uid,"stay")],refs[(uid,row["branch"])]
            original=json.loads(Path(last["raw_record"]).read_text())
            prompt=original["prompt"]
            _,rgb_a=annotated_image(a.observations,row,"stay",first,reviewer)
            image_b,rgb_b=annotated_image(a.observations,row,row["branch"],last,reviewer)
            real=reviewer.encode_image_from_array(np.concatenate((rgb_a,rgb_b),axis=1))
            duplicate=reviewer.encode_image_from_array(np.concatenate((rgb_b,rgb_b),axis=1))
            pair=dict(row,native_single=dict(target=last["parsed"],same="unmeasured",usage=original["usage"]),
                native_two_single_unanimity=dict(target="yes" if first["parsed"]==last["parsed"]=="yes"
                      else "no" if first["parsed"]==last["parsed"]=="no" else "uncertain",same="unmeasured"))
            comparison_prompt=appearance_only(prompt)+"\n\n"+suffix()
            arms=[("native_repeat",prompt,[image_b],True),
                  ("repeat_endpoint",comparison_prompt,[duplicate],False),
                  ("real_history",comparison_prompt,[real],False)]
            if int(uid[:2],16)%2:
                arms[1],arms[2]=arms[2],arms[1]
            for arm,q,images,is_native in arms:
                resp=ask(http,endpt,cache,q,images,arm,is_native,a.lock,a.reuse_native)
                parsed=response(resp.pop("raw"),parser,is_native)
                pair[arm]=dict(resp,**parsed)
            stream.write(json.dumps(pair,sort_keys=True,allow_nan=False)+"\n")
            results.append(pair)
            print(a.fold,row["scene"],row["row_index"],row["branch"],row["stratum"],len(results),flush=True)
    record(a.out/"summary.json",dict(fold=a.fold,n_registered=len(den),triggered=sum(r["cue"] for r in den),
        review_pairs=len(pairs),episodes_with_pairs=len({r["row_sha256"] for r in pairs}),
        unique_responses=len(list(cache.glob("*.json"))),
        new_http_calls=sum("reused_from" not in json.loads(f.read_text()) for f in cache.glob("*.json")),
        results=evaluate(results,refs),
        note="Only same-budget repeat_endpoint vs real_history isolates the effect of historic image content. Native single uses original category prompt and service defaults. Original-vs-repeat estimates stochastic output consistency. Optional inconclusive is never a NAV STOP. Results are verification measurements."))


if __name__=="__main__":
    main()
