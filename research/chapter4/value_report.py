"""Audit all registered rows, including missing cues, with paired scene uncertainty."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np

from paired_value import choose,read_run,predictors,training_counts,outcome,PRIMITIVE_COST
from source_pair import digest,save


def leave_scene_out(rows,pred):
    records=[]
    for scene in sorted({r["scene"] for r in rows}):
        train=[r for r in rows if r["scene"]!=scene]
        scenes,counts=training_counts(train,pred)
        table=predictors(scenes,counts)
        for r in rows:
            if r["scene"]!=scene:continue
            obj={k:r[k] for k in ("scene","row_sha256","row_index","category","acquired")}
            if r["acquired"]:
                g=pred[r["row_sha256"]]
                ref,best,scores=choose(r["prefix"],r["frozen_ranks"]["scores"],g,table)
                source=r["branches"]["stay"]["detections"][0]["gt"]
                labels={}
                for a in {ref,best,"stay","forward"}:
                    label,value=outcome(source,r["branches"][a])
                    labels[a]=dict(endpoint=label,raw_value=value,planned_actions=len(g["commands"][a]))
                obj.update(reference=ref,selected=best,prospective_scores=scores,labels=labels)
            records.append(obj)
    return records


def report(rows):
    scenes=sorted({r["scene"] for r in rows})
    counts=Counter()
    groups=defaultdict(list)
    choices=Counter()
    endpoints=defaultdict(Counter)
    for r in rows:
        counts["registered"]+=1
        values=np.zeros(5)
        if r["acquired"]:
            counts["triggered"]+=1
            labels=r["labels"]
            ref,sel=r["reference"],r["selected"]
            choices[sel]+=1
            counts["changed_action_plan"]+=sel!=ref
            for name,act in (("selected",sel),("reference",ref),("stay","stay"),("forward","forward")):
                endpoints[name][labels[act]["endpoint"]]+=1
                endpoints[name]["planned_actions"]+=labels[act]["planned_actions"]
            base,adv=labels[ref],labels[sel]
            win=adv["endpoint"]=="same_legal"
            was=base["endpoint"]=="same_legal"
            counts["same_instance_gained"]+=win and not was
            counts["same_instance_lost"]+=was and not win
            bad=adv["endpoint"]=="zero_overlap"
            prev_bad=base["endpoint"]=="zero_overlap"
            counts["extra_zero_overlap"]+=bad and not prev_bad
            counts["avoided_zero_overlap"]+=prev_bad and not bad
            step=adv["planned_actions"]-base["planned_actions"]
            diff=adv["raw_value"]-base["raw_value"]
            values=np.array([int(win)-int(was),int(bad)-int(prev_bad),step,diff,diff-PRIMITIVE_COST*step])
        groups[r["scene"]].append(values)
    # Ratio of summed per-scene numerators and denominators. Zero-trigger rows
    # remain in the denominator whenever their scene is resampled.
    rng=np.random.default_rng(20261212)
    clusters=rng.multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=5000)
    sizes=np.array([len(groups[sc]) for sc in scenes])
    totals=np.array([np.sum(groups[sc],axis=0) for sc in scenes])
    dist=clusters@totals/(clusters@sizes)[:,None]
    means=totals.sum(axis=0)/sizes.sum()
    keys=("delta_same_instance_per_registered","delta_zero_overlap_per_registered",
          "delta_planned_actions_per_registered","delta_visual_value_per_registered","delta_cost_adjusted_value_per_registered")
    return dict(counts=dict(counts),scenes=len(scenes),selected=dict(choices),endpoints=dict(endpoints),
                paired={k:dict(mean=float(means[i]),cluster_percentile95=np.quantile(dist[:,i],[.025,.975]).tolist())
                        for i,k in enumerate(keys)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="mode",required=True)
    train=s.add_parser("training_oof")
    train.add_argument("run",type=Path)
    train.add_argument("geometry",type=Path)
    test=s.add_parser("frozen_test")
    test.add_argument("scores",type=Path)
    for child in (train,test):child.add_argument("out",type=Path)
    a=p.parse_args()
    if a.mode=="training_oof":
        rows,pred,_=read_run(a.run,a.geometry)
        if {x["fold"] for x in json.loads((a.run/"protocol.json").read_text())["samples"]}!={"fit"}:
            raise ValueError("Cross-fitting restricted to training")
        records=leave_scene_out(rows,pred)
        identity=digest(a.run/"outcomes.jsonl")
    else:
        records=json.loads(a.scores.read_text())["records"]
        identity=digest(a.scores)
    result=report(records)
    save(a.out,dict(mode=a.mode,input_sha=identity,summary=result,records=records))
    print(json.dumps(result))
