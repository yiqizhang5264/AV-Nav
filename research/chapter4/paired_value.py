"""Fit scene-clustered action advantages from registered, physically executed camera branches.

This experiment predicts a detector-and-instance endpoint. Its outcome is
separate from visual verification, legal STOP and navigation success.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

if __package__:
    from .source_pair import digest,save
else:
    from source_pair import digest,save


PRIORS = (8.,12.,16.)
PRIMITIVE_COST = .02
N_BOOT = 400
FEATURES = ("source confidence band", "candidate motion family", "nonzero proposed surface",
            "view retains at least half of the source projected support")


def read_run(root, geometry):
    if not (root/"complete.json").is_file():
        raise ValueError("Incomplete source acquisition")
    meta=json.loads((root/"protocol.json").read_text())
    fitted=json.loads(geometry.read_text())
    if fitted["manifest_sha256"]!=meta["manifest_sha256"]:
        raise ValueError("Prediction manifest differs from acquisition")
    rows=[json.loads(x) for x in (root/"outcomes.jsonl").read_text().splitlines()]
    pred={r["uid"]:r for r in fitted["rows"]}
    keys=[r["row_sha256"] for r in rows]
    wanted=[r["row_sha256"] for r in meta["samples"]]
    if len(set(keys))!=len(keys) or set(keys)!=set(wanted) or set(keys)!=set(pred):
        raise ValueError("Incomplete, duplicate or unregistered acquisition")
    for r in rows:
        g=pred[r["row_sha256"]]
        if bool(r["acquired"])!=bool(g["triggered"]):
            raise ValueError("Trigger disagrees with prospective geometry")
        if not r["acquired"]:continue
        if (g["source_rgb"]!=r["prefix"][-1]["rgb_sha256"] or
                g["source_depth_sha256"]!=r["branches"]["stay"]["depth_sha256"]):
            raise ValueError("Unmatched camera state")
        if g["commands"]!={a:z["commands"] for a,z in r["branches"].items()}:
            raise ValueError("Prospective commands differ from executed commands")
    return rows,pred,fitted["implementation"]


def prepared(prefix,projection,geometry):
    # Only source RGB-D measurements, proposed poses and planned action counts enter.
    confidence=prefix[-1]["target_boxes"][0]["confidence"]
    band="strong" if confidence>=.8 else "weak"
    comparator="stay" if band=="strong" else "forward"
    base=projection["stay"]
    surface=any(h["survived"]>0 for h in geometry["hypotheses"])
    features={}
    for action,commands in geometry["commands"].items():
        if action in ("left","right"):family="rotate"
        elif action.startswith("side_"):family="lateral"
        elif action.startswith("retreat"):family="retreat"
        elif action.startswith("ahead") or action=="forward":family="approach"
        elif action.startswith("diagonal"):family="diagonal"
        else:family="stay"
        retained=bool(base and projection[action]>=.5*base)
        features[action]=([f"{band}/{family}",f"{band}/{action}",
                          f"{band}/{action}/{int(surface)}/{int(retained)}"],len(commands))
    return comparator,features


def outcome(source, branch):
    if not branch["achieved"]:return "unreached",0
    if not branch["detections"] or branch["detections"][0]["confidence"]<.8:
        return "no_strong_box",0
    top=branch["detections"][0]["gt"]
    if not source or not top:
        raise ValueError("Missing reference instance inventory")
    source_matches={x["instance"] for x in source if x["mask_iou"]>=.5}
    end_matches={x["instance"] for x in top if x["mask_iou"]>=.5}
    if source_matches & end_matches:return "same_legal",1
    if end_matches:return "any_other_or_new_legal",0
    if all(x["mask_iou"]==0 for x in top):return "zero_overlap",-1
    return "partial_or_ambiguous",0


def training_counts(rows,pred):
    # Related branches in the same episode share weight within a family.
    acc=defaultdict(lambda:defaultdict(lambda:[0.,0]))
    scenes=set()
    for row in rows:
        scene=row["scene"]
        scenes.add(scene)
        if not row["acquired"]:continue
        base,features=prepared(row["prefix"],row["frozen_ranks"]["scores"],pred[row["row_sha256"]])
        source=row["branches"]["stay"]["detections"][0]["gt"]
        y0=outcome(source,row["branches"][base])[1]
        ep=defaultdict(list)
        for action,(keys,_) in features.items():
            delta=outcome(source,row["branches"][action])[1]-y0
            for key in keys:ep[key].append(delta)
        for key,values in ep.items():
            acc[key][scene][0]+=float(np.mean(values))
            acc[key][scene][1]+=1
    return sorted(scenes),{k:dict(v) for k,v in acc.items()}


def predictors(scenes,table):
    rng=np.random.default_rng(20261212)
    n=len(scenes)
    draws=rng.multinomial(n,np.ones(n)/n,size=N_BOOT)
    weights=np.vstack((np.ones(n,dtype=int),draws))
    return {key:(weights@np.array([sc.get(s,[0.,0])[0] for s in scenes]),
                 weights@np.array([sc.get(s,[0.,0])[1] for s in scenes])) for key,sc in table.items()}


def choose(prefix,project,geometry,table):
    base,feats=prepared(prefix,project,geometry)
    scores={base:0.}
    for action,(keys,cost) in feats.items():
        if action==base:continue
        values=np.zeros(N_BOOT+1)
        for prior,key in zip(PRIORS,keys):
            total,count=table.get(key,(0.,0.))
            values=(total+prior*values)/(count+prior)
        lower=float(np.quantile(values[1:],.10))
        scores[action]=lower-PRIMITIVE_COST*(cost-feats[base][1])
    best=max(scores,key=lambda a:(scores[a],a==base,-feats[a][1],a))
    return base,best,scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","evaluate"))
    p.add_argument("run",type=Path)
    p.add_argument("geometry",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    rows,pred,implementation=read_run(a.run,a.geometry)
    if a.mode=="fit":
        scenes,table=training_counts(rows,pred)
        protocol=json.loads((a.run/"protocol.json").read_text())
        if {r["fold"] for r in protocol["samples"]}!={"fit"}:
            raise ValueError("Only fit scenes may supply calibration")
        save(a.model,dict(features=FEATURES,priors=PRIORS,cost=PRIMITIVE_COST,bootstrap=N_BOOT,
             endpoint="matched same source legal strong box +1; zero-overlap strong box -1; otherwise 0",
             cluster_quantile=.1,reference="source strong: stay; otherwise one forward",
             fit_scenes=scenes,registered=len(rows),triggered=sum(r["acquired"] for r in rows),
             fit_source_sha=digest(a.run/"outcomes.jsonl"),geometry_implementation=implementation,
             geometry_file_sha=digest(a.geometry),code_sha=digest(Path(__file__)),table=table))
        return
    m=json.loads(a.model.read_text())
    if m["code_sha"]!=digest(Path(__file__)) or implementation!=m["geometry_implementation"]:
        raise ValueError("Frozen scoring software changed")
    if set(m["fit_scenes"])&{r["scene"] for r in rows}:raise ValueError("Physical scene overlap")
    table=predictors(m["fit_scenes"],m["table"])
    results=[]
    for row in rows:
        out={k:row[k] for k in ("scene","row_sha256","row_index","category","acquired")}
        if row["acquired"]:
            g=pred[row["row_sha256"]]
            ref,pick,scores=choose(row["prefix"],row["frozen_ranks"]["scores"],g,table)
            labels={}
            for a_ in {ref,pick,"stay","forward"}:
                label,value=outcome(row["branches"]["stay"]["detections"][0]["gt"],row["branches"][a_])
                labels[a_]=dict(endpoint=label,raw_value=value,planned_actions=len(g["commands"][a_]))
            out.update(reference=ref,selected=pick,prospective_scores=scores,labels=labels)
        results.append(out)
    save(a.output,dict(model_sha=digest(a.model),outcomes_sha=digest(a.run/"outcomes.jsonl"),
           geometry_sha=digest(a.geometry),records=results))


if __name__=="__main__":main()
