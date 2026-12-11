"""Measure how often a later, physically bound write survives an actual new contour review."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from source_or_forward_review import ALIASES, DEPLOYED
from source_pair import digest, save


def label(det, complete):
    matched = [x["instance"] for x in det["legal"] if x["iou"] >= .5]
    if len(matched) == 1:
        return "matched", matched[0]
    if complete and det["legal"] and max(x["iou"] for x in det["legal"]) == 0:
        return "zero", None
    return "partial_or_unknown", None


def dominant(det):
    first = next(iter(det["dominant"]), None)
    if first and first["count"] >= .8 * max(1,det["mask_pixels"]) and first["raw"] is not None:
        return first["id"]
    return None


def run(a):
    if not subprocess.check_output(["git","-C",str(a.library),"rev-parse","HEAD"],text=True).startswith("b93fcea"):
        raise ValueError("Wrong native transport")
    sys.path.insert(0,str(a.library))
    from expanded_reviews import HELPER_SHA,WIRE_SHA,NativeTransport,endpoint,load_helper
    from lockbox_top_reviews import verify_record
    from view_seed_stability import SeededTransport
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for d in ("calls","reviews","requests","masks"):
        (a.out/d).mkdir(exist_ok=True)
    plan=json.loads(a.registration.read_text())
    spec=a.out/"design.json"
    design=dict(code=digest(Path(__file__)),source=digest(a.registration),seed=173,
                endpoints="A = first originally reviewed red mask; B = subsequent first unreviewed cloud. Primary denominator includes every registered eligible pair and all nonreproducible pairs separately. Evaluate B against legal episode instances.",
                policies="Compare original no additional review, review B in all bound pairs, and review B only when either image projects fewer than 10% of its valid mask rays onto a depth-consistent point within the other mask. Missing depths cause review. This threshold is fixed before counterfactual reviews. Positive original A is defined by historical log. Contemporary reproduction of A is a sensitivity stratum.",
                interpretation="Actual native single-contour decisions under fixed endpoint and seed. Accepting B does not simulate subsequent navigation. Dominant same/different requires a labelled instance occupying >=80% of mask in both views. The two directions can have different observable surface areas.")
    if not spec.exists():save(spec,design)
    if json.loads(spec.read_text())!=design:raise ValueError("Changed analysis")
    helper=load_helper(a.helper,"reuse_source_helper",HELPER_SHA)
    wire=load_helper(DEPLOYED/"vlm/server_wrapper.py","reuse_source_wire",WIRE_SHA)
    reviewer,parser=helper.native(DEPLOYED)
    reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    cache=sorted({*a.runs.glob("ch4_*/requests"),*a.out.parent.glob("*/requests")}-{a.out/"requests"})
    tx=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",a.out/"requests",cache,
                       a.runs/"ch4_20261211_split/offline_qwen_serial.lock",False)
    rows=[]
    for index,case in enumerate(plan["rows"]):
        uid=case["uid"]
        stem=f"{index:03d}_{uid.replace(':','_')}"
        path=a.source/(stem+".json")
        while not path.exists():time.sleep(4)
        row=json.loads(path.read_text())
        if row["uid"]!=uid:raise ValueError("Source changed")
        dest=a.out/"reviews"/(stem+".json")
        answer=dict(uid=uid,scene=case["scene"],status=row["status"],source_sha=digest(path),
                    gap=case["following"]["gap"],original_success=case["success"])
        if row["status"]=="bound_pair":
            labels={}
            for name,b in row["branches"].items():
                det=b["detections"][0]
                role,instance=label(det,row["complete_inventory"])
                entry=dict(row_sha256=row["row_sha256"],arm=name,box_index=0,roles=["original_cold_write"])
                p=a.out/"calls"/(stem+"_"+name+".json")
                if not p.exists():
                    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(tx,173)))
                    q=endpoint(entry,row,a.source,reviewer,tx,ALIASES[row["category"]],wire,17662,a.out,False)
                    save(p,dict(q,seed=173))
                obs=json.loads(p.read_text())
                if obs["seed"]!=173:raise ValueError("Review seed differs")
                verify_record(obs,a.source,row,reviewer,helper,ALIASES[row["category"]],a.out/"requests",173)
                labels[name]=dict(role=role,instance=instance,dominant_id=dominant(det),
                      answer=obs.get("parsed") if obs.get("parse_ok") else "abstain",request=obs.get("request_sha256"))
            old,new=labels["original_review"],labels["unreviewed_write"]
            support=row["spatial_support"]
            retained=all(support[k]["proportion"] is not None and support[k]["proportion"]>=.10 for k in ("forward","reverse"))
            known=old["dominant_id"] is not None and new["dominant_id"] is not None
            answer.update(labels=labels,surface_supported=retained,support=support,
                          dominant_relation=("same" if old["dominant_id"]==new["dominant_id"] else "different") if known else "unknown",
                          methods={})
            for name,query in (("historical_no_requery",False),("requery_all",True),("requery_if_unsupported",not retained)):
                accept=not query or new["answer"]=="yes"
                answer["methods"][name]=dict(calls=int(query),accept=int(accept),accepted_matched=int(accept and new["role"]=="matched"),
                        accepted_zero=int(accept and new["role"]=="zero"),accepted_unresolved=int(accept and new["role"]=="partial_or_unknown"))
        if dest.exists():
            if json.loads(dest.read_text())!=answer:raise ValueError("Existing review score changed")
        else:save(dest,answer)
        rows.append(answer)
    status=Counter(r["status"] for r in rows)
    metrics=defaultdict(Counter);relations=Counter();strata=Counter()
    for row in rows:
        if "methods" not in row:continue
        a1,b1=row["labels"]["original_review"],row["labels"]["unreviewed_write"]
        strata["/".join([a1["answer"],b1["answer"],b1["role"]])]+=1
        relations[f'{row["dominant_relation"]}/support={row["surface_supported"]}']+=1
        for method,values in row["methods"].items():metrics[method].update(values)
    save(a.out/"summary.json",dict(registered=len(rows),status=status,totals=metrics,
            source_answer_new_answer_new_legal=strata,dominant_relation_and_association=relations,design=digest(spec)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("runs","registration","source","library","helper","out"):parser.add_argument(arg,type=Path)
    run(parser.parse_args())
