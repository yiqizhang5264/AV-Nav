"""Fit, lock, or score the scene-separated linked-instance decision experiment."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

import instance_decision_value as method
from source_pair import digest,save


def code_id():
    return {p.name:digest(p) for p in (Path(__file__),Path(method.__file__))}


def source_vars(r):
    return {k:r[k] for k in ("row_sha256","category","row_index","acquired","scene")}


def choose_measured(model,row):
    item=source_vars(row)
    if row["acquired"]:
        costs={k:v["commands"] for k,v in row["views"].items()}
        proj={k:v["projected_support"] for k,v in row["views"].items()}
        item.update(source_signal=row["source_signal"],decision=method.decide(model,row["source_signal"],costs,proj))
    return item


def score_item(model,choice,row):
    result=dict(choice)
    if not choice["acquired"]:
        return result
    signal=row["source_signal"]
    if signal!=choice["source_signal"]:
        raise ValueError("Wrong verdict entered action prediction")
    d=choice["decision"]
    y=row["source_label"]
    result["source_label"]=y
    result["eligible"]=sum(v["informative"] for v in row["views"].values())
    result["views"]={}
    for a,v in row["views"].items():
        if v["commands"]!=d["costs"][a]:
            raise ValueError("Scoring a different camera plan")
        p=method.update(model,signal,a,v)
        last=(method.source_probability(model,v["signal"]) if v["informative"] else d["prior"])
        result["views"][a]=dict(p_after=p,linked=v["linked"],informative=v["informative"],signal=v["signal"],
                                issued=v["commands"],scores=method.scores(p,y) if y is not None else None,
                                latest_scores=method.scores(last,y) if y is not None else None)
    return result


def summarize(records):
    counts=Counter()
    choices=Counter()
    aggregate=defaultdict(Counter)
    effects=defaultdict(list)
    any_linked=Counter()
    for r in records:
        counts["registered"]+=1
        if not r["acquired"]:
            counts["no_source"]+=1
            continue
        counts["source_observed"]+=1
        d=r["decision"]
        choices[d["selected"]]+=1
        if r["eligible"]:
            counts["source_with_a_linked_new_candidate_view"]+=1
        if r["source_label"] is None:
            counts["partial_unresolved"]+=1
            continue
        y=r["source_label"]
        counts["label_positive" if y else "label_zero_overlap"]+=1
        outcomes=r["views"]
        p0=outcomes["stay"]["scores"]
        if r["eligible"]:
            any_linked["rows"]+=1
            vs=[x["scores"] for x in outcomes.values() if x["informative"]]
            latest=[x["latest_scores"] for x in outcomes.values() if x["informative"]]
            any_linked["unique_actions"]+=len(vs)
            for metric in ("brier","correct","log_loss"):
                any_linked["mean_per_source_delta_"+metric]+=np.mean([x[metric]-p0[metric] for x in vs])
                any_linked["mean_per_source_vs_last_"+metric]+=np.mean([x[metric]-v[metric] for x,v in zip(vs,latest)])
        arms={"selected":d["selected"],"no_cost":d["no_cost"],"without_projection":d["without_projection"],
              "source":"stay","direct":"forward","cheap":d["cheap"]}
        for policy,command in arms.items():
            v=outcomes[command]
            s=v["scores"]
            for metric in ("brier","log_loss","correct","approach"):
                aggregate[policy][metric]+=s[metric]
            aggregate[policy]["positive_approaches"]+=int(y==1 and s["approach"])
            aggregate[policy]["zero_overlap_approaches"]+=int(y==0 and s["approach"])
            aggregate[policy]["planned_actions"]+=v["issued"]
            aggregate[policy]["changed_binary_decision"]+=(s["approach"]!=p0["approach"])
        a,b=outcomes[d["selected"]],outcomes[d["cheap"]]
        effects[r["scene"]].append([a["scores"]["brier"]-b["scores"]["brier"],
                                    a["scores"]["correct"]-b["scores"]["correct"],a["issued"]-b["issued"]])
    n=counts["label_positive"]+counts["label_zero_overlap"]
    totals={}
    for policy,m in aggregate.items():
        totals[policy]={k:float(v/n) if k in ("brier","log_loss") else int(v) for k,v in m.items()}
    means={k:float(v/any_linked["rows"]) if k.startswith("mean_") else int(v) for k,v in any_linked.items()}
    c={}
    if effects:
        # Cluster the measured paired effects conditional on unambiguous source identity.
        scene=sorted(effects)
        summ=np.array([np.sum(effects[k],axis=0) for k in scene])
        sizes=np.array([len(effects[k]) for k in scene])
        rng=np.random.default_rng(20261212)
        sampled=rng.multinomial(len(scene),np.full(len(scene),1/len(scene)),size=4000)
        dist=(sampled@summ)/(sampled@sizes)[:,None]
        for j,k in enumerate(("brier","correct","planned_actions")):
            c[k]=dict(mean=float(summ[:,j].sum()/sizes.sum()),scene_interval95=np.quantile(dist[:,j],[.025,.975]).tolist())
    return dict(counts=dict(counts),selected=dict(choices),outcomes=totals,all_linked_equal_episode_weight=means,
                vs_cheap_known_source=c)


def calibrate(measured,design,model,out):
    d=json.loads(measured.read_text())
    if d["fold"]!=["fit"]:
        raise ValueError("Restricted to training scenes")
    rows=d["rows"]
    scenes=sorted({r["scene"] for r in rows})
    main=method.fit(rows)
    save(model,dict(model=main,fit_source_sha=d["source_sha"],training_sha=digest(measured),algorithm_sha=code_id(),
                    preregistration_sha=digest(design),fit_scenes=scenes,fit_ids=sorted(r["row_sha256"] for r in rows)))
    records=[]
    for sc in scenes:
        m=method.fit([r for r in rows if r["scene"]!=sc])
        for r in rows:
            if r["scene"]==sc:
                records.append(score_item(m,choose_measured(m,r),r))
    save(out,dict(model_sha=digest(model),summary=summarize(records),records=records))


def prospective(table,verdicts,model,out):
    m=json.loads(model.read_text())
    if m["algorithm_sha"]!=code_id():
        raise ValueError("Model differs")
    rows=list(map(json.loads,table.read_text().splitlines()))
    source_reviews=json.loads(verdicts.read_text())
    if set(m["fit_ids"]).intersection(r["row_sha256"] for r in rows) or len({r["row_sha256"] for r in rows})!=len(rows):
        raise ValueError("Repeated or non-prospective source")
    need=set()
    result=[]
    for r in rows:
        entry=source_vars(r)
        if r["acquired"]:
            if r["prefix"][-1]["target_boxes"][0]["confidence"]>=.8:
                need.add(r["row_sha256"])
                sig=source_reviews[r["row_sha256"]]
            else:
                sig="weak"
            if sig not in ("yes","no","invalid","weak"):
                raise ValueError("Invalid source observation")
            costs={a:len(actions) for a,actions in r["geometry"]["commands"].items()}
            entry.update(source_signal=sig,decision=method.decide(m["model"],sig,costs,r["frozen_ranks"]["scores"]))
        result.append(entry)
    if need!=set(source_reviews):
        raise ValueError("Unregistered source reviews")
    save(out,dict(model_sha=digest(model),source_table_sha=digest(table),source_verdicts_sha=digest(verdicts),records=result))


def evaluate(measured,model,choices,out):
    d=json.loads(measured.read_text())
    m=json.loads(model.read_text())
    if m["algorithm_sha"]!=code_id():
        raise ValueError("Model differs")
    raw={r["row_sha256"]:r for r in d["rows"]}
    if set(raw).intersection(m["fit_ids"]):
        raise ValueError("Training data in evaluation")
    if choices:
        frozen=json.loads(choices.read_text())
        if frozen["model_sha"]!=digest(model):
            raise ValueError("Different model")
        inputs=frozen["records"]
    else:
        if set(r["scene"] for r in raw.values()).intersection(m["fit_scenes"]):
            raise ValueError("Same scenes require source-only prediction lock")
        inputs=[choose_measured(m["model"],r) for r in raw.values()]
    if len(inputs)!=len(raw) or set(raw)!={r["row_sha256"] for r in inputs}:
        raise ValueError("Prediction population differs")
    records=[score_item(m["model"],r,raw[r["row_sha256"]]) for r in inputs]
    save(out,dict(model_sha=digest(model),measurement_sha=digest(measured),choices_sha=digest(choices) if choices else None,
                  summary=summarize(records),records=records))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="op",required=True)
    for n,args in (("fit",("measured","design","model","out")),("propose",("table","verdicts","model","out")),
                   ("score",("measured","model","out"))):
        cmd=sub.add_parser(n)
        for arg in args:cmd.add_argument(arg,type=Path)
        if n=="score":cmd.add_argument("--choices",type=Path)
    a=ap.parse_args()
    if a.op=="fit":calibrate(a.measured,a.design,a.model,a.out)
    elif a.op=="propose":prospective(a.table,a.verdicts,a.model,a.out)
    else:evaluate(a.measured,a.model,a.choices,a.out)
