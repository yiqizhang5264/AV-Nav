"""Score the registered stationary-review, one-step and sequential decisions using actual issued requests."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
from source_or_forward_review import FOLDS, ARMS
from source_pair import digest,save


def identity(det):
    found=[x["instance"] for x in det["gt"] if x["mask_iou"]>=.5]
    if len(found)==1:return "matched",found[0]
    return ("zero",None) if det["gt"] and max(x["mask_iou"] for x in det["gt"])==0 else ("ambiguous",None)


def verdict(choice,allow_weak):
    if not choice or choice["status"]!="reviewed" or (not allow_weak and choice["score"]<.8):
        return False,0
    return choice["parse_ok"] and choice["parsed"]=="yes",1


def assess(row,observed,arm):
    if not row["acquired"]:return dict(cost=0,calls=0,no_source=1,correct=0,zero=0,any_legal=0)
    stay,forward=(observed[a] for a in ("stay","forward"))
    selected="stay"
    extra=0
    if arm=="native_stay":ok,n=verdict(stay,False)
    elif arm=="review_stay":ok,n=verdict(stay,True)
    elif arm=="native_stay_or_forward":
        selected="stay" if row["branches"]["stay"]["detections"][0]["confidence"]>=.8 else "forward"
        ok,n=verdict(observed[selected],False)
    elif arm=="move_and_review":
        selected="forward"
        ok,n=verdict(forward,True)
    elif arm=="review_first_then_native_forward":
        ok,n=verdict(stay,True)
        if not ok:
            extra=n
            selected="forward"
            ok,n=verdict(forward,False)
    else:raise ValueError(arm)
    branch=row["branches"][selected]
    base,sid=identity(row["branches"]["stay"]["detections"][0])
    role,other=identity(branch["detections"][0]) if branch["detections"] else ("missing",None)
    correct=bool(ok and base=="matched" and role=="matched" and sid==other)
    return dict(cost=len(branch["commands"]),calls=n+extra,correct=int(correct),any_legal=int(ok and role=="matched"),
                zero=int(ok and role=="zero"),ambiguous=int(ok and role=="ambiguous"),
                accepted=int(ok),arrived=int(branch["achieved"]),no_source=0)


def bootstrap(records,arm,reference,attr):
    by_scene=defaultdict(list)
    for r in records:
        by_scene[r["scene"]].append(r["results"][arm].get(attr,0)-r["results"][reference].get(attr,0))
    group=np.array([(sum(v),len(v)) for _,v in sorted(by_scene.items())],dtype=float)
    draws=np.random.default_rng(419).integers(0,len(group),(3000,len(group)))
    s=group[draws].sum(axis=1)
    return dict(delta_per_registered=float(group[:,0].sum()/group[:,1].sum()),
                scene_cluster_95=np.quantile(s[:,0]/s[:,1],[.025,.975]).tolist())


def score(runs,archive,out):
    spec=json.loads((archive/"protocol.json").read_text())
    done=json.loads((archive/"completed.json").read_text())
    if done["protocol_sha"]!=digest(archive/"protocol.json"):raise ValueError("Changed enrollment")
    out.mkdir(parents=True,exist_ok=False)
    totals={}
    for fold,suffix in FOLDS.items():
        src=runs/("ch4_source_views_20261211_"+suffix)/"outcomes.jsonl"
        if digest(src)!=spec["sha"][fold]:raise ValueError("Source views changed")
        rows=[]
        for item in map(json.loads,src.open()):
            uid=item["row_sha256"]
            calls={a:json.loads((archive/"reviews"/f"{fold}_{uid}_{a}.json").read_text()) for a in ("stay","forward")} if item["acquired"] else {}
            source=item["branches"]["stay"]["detections"][0] if item["acquired"] else None
            rows.append(dict(uid=uid,scene=item["scene"],category=item["category"],observed=item["acquired"],
                 source_group=identity(source)[0] if source else None,source_score=source["confidence"] if source else None,
                 source_verdict=(calls["stay"].get("parsed") if calls else None),
                 results={a:assess(item,calls,a) for a in ARMS}))
        table={}
        for a in ARMS:
            c=Counter()
            for q in rows:c.update(q["results"][a])
            table[a]=dict(c)
        weak=[r for r in rows if r["observed"] and r["source_score"]<.8]
        by_identity=Counter((r["source_group"],r["source_verdict"]) for r in weak)
        ci={a:{k:bootstrap(rows,a,"native_stay_or_forward",k) for k in ("correct","any_legal","zero","calls","cost")}
            for a in ARMS if a!="native_stay_or_forward"}
        totals[fold]=dict(registered=len(rows),cues=sum(r["observed"] for r in rows),weak=len(weak),totals=table,
                          weak_source_review=[dict(truth=k[0],qwen=k[1],n=n) for k,n in by_identity.items()],
                          paired_against_native_stay_or_forward=ci)
        save(out/(fold+"_rows.json"),rows)
    save(out/"summary.json",dict(results=totals,source_review_sha=digest(archive/"completed.json"),
         unit="Actually observed single image acceptance; legal pixels evaluated offline, no terminal navigation. Separate folds and scene clustering; 407 shares fit scenes."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","archive","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    score(a.runs,a.archive,a.out)
