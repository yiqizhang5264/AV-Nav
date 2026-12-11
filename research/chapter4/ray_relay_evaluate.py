"""Evaluate the sealed weak-cue actions on physically executed same-instance surfaces."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from ray_relay_calibrate import DEV_MANIFEST
from voxel_context_source import digest,put

ARMS=("relay_stay","relay_forward","relay_straight4","relay_point","relay_censored")


def keyed(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    result={r["row_sha256"]:r for r in rows}
    if len(result)!=len(rows):raise ValueError("A row identity is duplicated")
    return result


def measure(b,source_id,source_group):
    det=b["detections"][0] if b["detections"] else None
    near=b["near_surface"];er=near["eroded_pixels"];n=near["measurable_pixels"]
    cut=max(100,int(np.ceil(er*.5)))
    reached=bool(b["achieved"])
    top=max((q["mask_iou"] for q in det["gt"]),default=0.) if det else None
    iou=next((q["mask_iou"] for q in det["gt"] if q["instance"]==source_id),0.) if det and source_id is not None else 0.
    count=near["legal_measurable_pixels"].get(str(source_id),0) if source_id is not None else 0
    opportunity=bool(reached and source_id is not None and iou>=.5 and count>=cut)
    false=bool(reached and source_group=="zero" and det is not None and det["confidence"]>=.8 and top==0 and n>=cut)
    switch=bool(reached and source_group=="zero" and top is not None and top>=.5)
    return dict(commands=b["commands"],actions=len(b["commands"]),travel_m=sum(m["moved_m"] for m in b["motions"]),
        reached=reached,collisions=sum(bool(m["collision"]) for m in b["motions"]),direct_same=opportunity,
        strong_direct_same=bool(opportunity and det["confidence"]>=.8),false_strong_measured=false,
        reached_no_false_or_switch=bool(reached and source_group=="zero" and not false and not switch),
        switched_legal_from_zero=switch,
        same_source_iou=iou,top_iou=top,top_confidence=float(det["confidence"]) if det else None,
        eroded_pixels=er,measurable=n,legal_measurable=count,cut=cut)


def effect(rows,arm,baseline,full):
    ids=sorted({r["scene"] for r in rows})
    ds=[];wins=loss=0
    for s in ids:
        group=[r for r in rows if r["scene"]==s]
        delta=cost=0
        for r in group:
            a=r["arms"].get(arm,{});b=r["arms"].get(baseline,{})
            shift=int(a.get("direct_same",False))-int(b.get("direct_same",False))
            wins+=shift==1;loss+=shift==-1;delta+=shift;cost+=a.get("actions",0)-b.get("actions",0)
        ds.append([delta,cost,len(group)])
    agg=np.asarray(ds,float)
    rng=np.random.default_rng(612180)
    which=rng.integers(0,len(agg),size=(5000,len(agg)))
    draw=agg[which].sum(axis=1)
    return dict(n=full,scene_count=len(ds),recover=wins,regress=loss,net=wins-loss,
        per_start_delta=(wins-loss)/full,ci=np.percentile(draw[:,0]/draw[:,2],[2.5,97.5]).tolist(),
        extra_commands_per_start=float(agg[:,1].sum()/full),
        extra_cost_ci=np.percentile(draw[:,1]/draw[:,2],[2.5,97.5]).tolist())


def main(a):
    endpoint=a.base/"endpoints";lock=a.base/"locked"
    while not (endpoint/"complete.json").is_file():
        if not a.wait:raise ValueError("No complete prospective endpoints")
        time.sleep(30)
    seal=json.loads((a.pred/"seal.json").read_text());ls=json.loads((lock/"locked.json").read_text())
    done=json.loads((endpoint/"complete.json").read_text())
    for path,expected in [(a.pred/"actions.jsonl",seal["action_sha"]),(lock/"choices.jsonl",ls["choices_sha"]),
                          (endpoint/"outcomes.jsonl",done["sha"]),(a.base/"registration/manifest.json",DEV_MANIFEST)]:
        if digest(path.read_bytes())!=expected:raise ValueError("Changed sealed input "+str(path))
    assert done["n"]==ls["n"]==seal["n"]==180 and ls["relay_sha"]==seal["action_sha"]
    inputs=keyed(a.pred/"actions.jsonl");plans=keyed(lock/"choices.jsonl");eps=keyed(endpoint/"outcomes.jsonl")
    meta={r["row_sha256"]:r for r in json.loads((a.pred/"source_geometry.json").read_text())}
    assert set(inputs)==set(plans)==set(eps)==set(meta)
    rows=[]
    for uid,pred in inputs.items():
        e=eps[uid];status=meta[uid]["status"]
        row=dict(uid=uid,status=status,category=e["category"],scene=e["scene"],row_index=e["row_index"],arms={})
        if status=="weak":
            first=e["branches"]["stay"]["detections"][0];matches=[q["instance"] for q in first["gt"] if q["mask_iou"]>=.5]
            assert len(matches)<=1 and first["confidence"]<.8
            group="legal" if matches else "partial" if max((q["mask_iou"] for q in first["gt"]),default=0)>0 else "zero"
            row.update(source_group=group,source_id=matches[0] if matches else None)
            for name in ARMS:
                branch=plans[uid]["controls"]["relay/"+name]
                b=e["branches"][branch]
                if b["commands"]!=pred["controls"][name]:raise ValueError("Executed command mismatch")
                row["arms"][name]=measure(b,row["source_id"],group)
        else:assert not pred["controls"]
        rows.append(row)
    weak=[r for r in rows if r["status"]=="weak"]
    scores={}
    for arm in ARMS:
        s=Counter()
        for r in weak:
            m=r["arms"][arm]
            for k in ("actions","reached","direct_same","strong_direct_same","collisions","false_strong_measured",
                      "reached_no_false_or_switch","switched_legal_from_zero"):s[k]+=m[k]
            s["travel_m"]+=m["travel_m"];s["moved_weak"]+=bool(m["actions"])
            if r["source_group"]=="zero":s["commands_on_zero"]+=m["actions"]
        scores[arm]=s
    effects={k:{b:effect(dataset,"relay_censored",b,len(dataset)) for b in ARMS if b!="relay_censored"}
             for k,dataset in [("full",rows),("weak",weak)] if dataset}
    a.out.mkdir(exist_ok=False,parents=True)
    put(a.out/"summary.json",dict(n=len(rows),status=Counter(r["status"] for r in rows),
        source_groups=Counter(r["source_group"] for r in weak),arms=scores,effects=effects,
        source_seal=seal["action_sha"],shared_choices=ls["choices_sha"],observed_endpoints=done["sha"]))
    put(a.out/"rows.json",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("base","pred","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--wait",action="store_true")
    main(p.parse_args())
