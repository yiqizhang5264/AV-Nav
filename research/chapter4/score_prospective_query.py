"""Score frozen 180-start decisions only after both independent action locks and physical endpoints are complete."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from lock_query_motion import MODEL, COHORT
from query_motion_policy import ARMS, REFERENCE, utility
from score_source_review import assess, bootstrap, identity
from source_pair import digest,save


def read(p):return json.loads(p.read_text())


def score(root,choices,out):
    out.mkdir(parents=True,exist_ok=True)
    design=dict(code=digest(Path(__file__)),model=MODEL,manifest=COHORT,primary_utility="any_legal - zero - .02*(calls+actions)",
        outcomes=["same initially legal instance","any legal instance","zero legal overlap","partial/ambiguous","actual attempted actions","actually indicated review calls"],
        data="All 180 registered, incremental efficacy against inexpensive one-step reference, scene-block bootstrap and per-start sensitivity. Never read endpoints before actual decisions and reviews finish.")
    spec=out/"design.json"
    if not spec.exists():save(spec,design)
    if read(spec)!=design:raise ValueError("Changed evaluation design")
    survey=root/"endpoints"
    measured=root/"confirmations"
    gates=[choices/"locked.json",root/"locked/locked.json",survey/"complete.json",measured/"complete.json"]
    while not all(p.is_file() for p in gates):time.sleep(15)
    a,s,end,review=[read(p) for p in gates]
    cmd=choices/"commands.jsonl"
    if a["model_sha"]!=MODEL or s["registration_sha"]!=COHORT or s["root_sha"]!=digest(cmd) or s["source_sha"]!=a["src_sha"]:
        raise ValueError("Chosen actions differ from plan")
    epfile=survey/"outcomes.jsonl"
    callfile=measured/"decisions.jsonl"
    if digest(epfile)!=end["sha"] or digest(callfile)!=review["sha256"]:raise ValueError("Endpoint integrity failure")
    predictions={q["row_sha256"]:q for q in map(json.loads,cmd.open())}
    calls={(q["row_sha256"],q["arm"]):q for q in map(json.loads,callfile.open())}
    rows=[]
    for q in map(json.loads,epfile.open()):
        uid=q["row_sha256"]
        p=predictions.pop(uid)
        if bool(p["features"])!=q["acquired"]:raise ValueError("New-start trigger differs")
        selected={m:p["choices"][m]["method"] if q["acquired"] else "native_stay" for m in ("no_features","score","rgbd")}
        used={}
        source_group=None
        if q["acquired"]:
            rename={}
            for name,cmds in (("stay",[]),("forward",[1])):
                match=[n for n,b in q["branches"].items() if b["commands"]==cmds]
                if len(match)!=1:raise ValueError("Missing or duplicate physical comparator")
                n=match[0]
                branch=q["branches"][n]
                v=calls[uid,n]
                if v["seed"]!=173 or v["rgb_sha256"]!=branch["rgb_sha256"]:raise ValueError("Camera/review binding changed")
                rename[name]=branch
                used[name]=v
            q=dict(q,branches=rename)
            score=q["branches"]["stay"]["detections"][0]["confidence"]
            if score!=p["features"][0]:raise ValueError("After-action data disagree with frozen source")
            source_group=identity(q["branches"]["stay"]["detections"][0])[0]
        results={method:assess(q,used,method) for method in ARMS}
        results.update({m:results[method].copy() for m,method in selected.items()})
        for v in results.values():
            v["utility"]=utility(v)
            v["lower_utility"]=v["utility"]-v.get("ambiguous",0)
            v["upper_utility"]=v["utility"]+v.get("ambiguous",0)
        rows.append(dict(uid=uid,scene=q["scene"],category=q["category"],source_group=source_group,
                    cued=q["acquired"],choices=selected,results=results))
    if len(rows)!=180 or predictions:raise ValueError("Incomplete evaluation")
    names=(*ARMS,"no_features","score","rgbd")
    metrics={}
    for name in names:
        total=Counter()
        for q in rows:total.update(q["results"][name])
        ci={k:bootstrap(rows,name,REFERENCE,k) for k in ("correct","any_legal","zero","calls","cost","utility")}
        metrics[name]=dict(counts=dict(total),paired_against_reference=ci)
    save(out/"rows.json",rows)
    save(out/"summary.json",dict(registered=len(rows),cued=sum(r["cued"] for r in rows),sources=dict(Counter(str(r["source_group"]) for r in rows)),
         choices_sha=digest(cmd),endpoint_sha=digest(epfile),review_sha=digest(callfile),
         scene_count=len({r["scene"] for r in rows}),metrics=metrics,results_sha=digest(out/"rows.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","choices","out"):p.add_argument(n,type=Path)
    a=p.parse_args();score(a.root,a.choices,a.out)
