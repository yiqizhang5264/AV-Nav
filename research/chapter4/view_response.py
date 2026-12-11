"""Fit and seal a small source-only detector-response table, then score held-out views.

This target is a matched detector observation after native motion, not eventual SR.
All scoring features are available before the branch executes. Candidate poses that
are not reached count as unresolved. A strong box at stay is already observed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


PLANS = {"stay": (), "left": (2,), "right": (3,), "forward": (1,),
         "diagonal_left": (2,1,3), "diagonal_right": (3,1,2)}
LABELS=("support","false_support","unresolved")
PRIOR=4.
ACTION_COST=.02


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,obj):
    with p.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def observations(path,manifest,fold):
    protocol=json.loads((path/"protocol.json").read_text())
    expected={r["row_sha256"]:r for r in json.loads(manifest.read_text())["pilot"] if r["fold"]==fold}
    rows=[json.loads(line) for line in (path/"outcomes.jsonl").read_text().splitlines()]
    keys=[r["row_sha256"] for r in rows]
    if (len(keys)!=len(set(keys)) or set(keys)!=set(expected) or not (path/"complete.json").is_file()
            or protocol["manifest_sha256"]!=sha(manifest)):
        raise ValueError("Input does not match the complete pre-registered fold")
    for row in rows:
        spec=expected[row["row_sha256"]]
        if (row["scene"],row["row_index"])!=(spec["scene"],spec["row_index"]):
            raise ValueError("Row identity mismatch")
        if row["acquired"]:
            if set(row["branches"])!=set(PLANS):
                raise ValueError("Incomplete action pool")
            for name,arm in row["branches"].items():
                if tuple(arm["commands"])!=PLANS[name]:
                    raise ValueError("Changed primitive sequence")
    return rows


def keys_for(prefix, scores, action):
    conf=prefix[-1]["target_boxes"][0]["confidence"]
    family=("stay" if action=="stay" else "turn" if action in ("left","right") else
            "forward" if action=="forward" else "diagonal")
    source="strong" if conf>=.8 else "weak"
    ratio=scores[action]/max(1,scores["stay"])
    coverage="lost" if ratio<.5 else "similar" if ratio<=1.5 else "expanded"
    return ("all",source,f"{source}/{family}",f"{source}/{family}/{coverage}")


def response(row,action):
    branch=row["branches"][action]
    if not branch["achieved"] or not branch["detections"]:
        return "unresolved"
    top=branch["detections"][0]
    if top["confidence"]<.8:
        return "unresolved"
    source=row["branches"]["stay"]["detections"][0]["gt"]
    source_hit=max(source,key=lambda v:v["mask_iou"])
    same=source_hit["instance"] if source_hit["mask_iou"]>=.5 else None
    hits=[v for v in top["gt"] if v["mask_iou"]>=.5]
    # For an invalid/unmatched initial proposal no instance identity is established.
    # A legal target newly acquired counts as detection support, not re-identification.
    correct=any(same is None or v["instance"]==same for v in hits)
    return "support" if correct else "false_support"


def fit(rows):
    counts=defaultdict(Counter)
    for row in rows:
        if not row["acquired"]: continue
        for action in PLANS:
            for key in keys_for(row["prefix"],row["frozen_ranks"]["scores"],action):
                counts[key][response(row,action)]+=1
    if not counts:
        raise ValueError("No fit triggers")
    return {k:dict(v) for k,v in counts.items()}


def predict(counts,keys):
    probs=dict.fromkeys(LABELS,1/3)
    for key in keys:
        numbers=counts.get(key,{})
        n=sum(numbers.values())
        probs={k:(numbers.get(k,0)+PRIOR*probs[k])/(n+PRIOR) for k in LABELS}
    return probs


def choices(counts,prefix,scores):
    # No branch images, executed poses, masks, detections or labels enter this call.
    prob={a:predict(counts,keys_for(prefix,scores,a)) for a in PLANS}
    order=lambda a: (len(PLANS[a]),a)
    def pick(values):
        return min(PLANS,key=lambda a:(-values[a],*order(a)))
    return prob,dict(stay="stay",direct="forward",geometry=pick(scores),
        fitted=pick({a:p["support"]-p["false_support"]-ACTION_COST*len(PLANS[a]) for a,p in prob.items()}))


def evaluate(rows,counts):
    out=[]
    for row in rows:
        record={k:row[k] for k in ("scene","row_sha256","row_index","category","acquired")}
        if row["acquired"]:
            scores=row["frozen_ranks"]["scores"]
            probs,chosen=choices(counts,row["prefix"],scores)
            labels={a:response(row,a) for a in PLANS}
            util={a:float(l=="support")-float(l=="false_support")-ACTION_COST*len(PLANS[a]) for a,l in labels.items()}
            record.update(chosen=chosen, labels=labels, predictions=probs,
                value={m:util[a] for m,a in chosen.items()},regret={m:max(util.values())-util[a] for m,a in chosen.items()},
                brier=sum(sum((p[l]-int(labels[a]==l))**2 for l in LABELS) for a,p in probs.items())/len(PLANS))
        out.append(record)
    activated=[r for r in out if r["acquired"]]
    summary=dict(registered=len(out),episodes_triggered=len(activated),scenes=len({r["scene"] for r in rows}))
    if activated:
        summary["policy"]={}
        for m in activated[0]["chosen"]:
            chosen=[r["chosen"][m] for r in activated]
            summary["policy"][m]=dict(labels=dict(Counter(r["labels"][a] for r,a in zip(activated,chosen))),
                choices=dict(Counter(chosen)),avg_extra_actions=sum(len(PLANS[a]) for a in chosen)/len(chosen),
                mean_regret=sum(r["regret"][m] for r in activated)/len(chosen))
        summary["brier_per_trigger"]=sum(r["brier"] for r in activated)/len(activated)
    return dict(summary=summary,records=out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","test"))
    p.add_argument("manifest",type=Path)
    p.add_argument("observations",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.mode=="fit":
        rows=observations(a.observations,a.manifest,"fit")
        save(a.model,dict(train_scenes=sorted({r["scene"] for r in rows}),sha256=sha(a.observations/"outcomes.jsonl"),
             manifest_sha256=sha(a.manifest),prior_pseudocount=PRIOR,cost_per_primitive=ACTION_COST,
             endpoint="strong >=0.80 YOLO, IoU>=0.50 to same legal source instance when established; any legal otherwise",
             counts=fit(rows),source_code=sha(Path(__file__))))
    else:
        model=json.loads(a.model.read_text())
        rows=observations(a.observations,a.manifest,"development")
        if set(model["train_scenes"]) & {r["scene"] for r in rows} or model["source_code"]!=sha(Path(__file__)):
            raise ValueError("Fold or frozen scoring implementation mismatch")
        if model["manifest_sha256"]!=sha(a.manifest): raise ValueError("Manifest changed")
        result=evaluate(rows,model["counts"])
        save(a.output,dict(model_sha256=sha(a.model),outcomes_sha256=sha(a.observations/"outcomes.jsonl"),**result))
        print(json.dumps(result["summary"],indent=2))


if __name__=="__main__":
    main()
