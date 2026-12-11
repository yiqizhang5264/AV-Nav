"""Train class-agnostic stop-evidence readouts on preregistered target-relative training cameras only."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from source_pair import digest,save


FEATURES={"score":["score"],
          "depth":["has_metric","z10","z50","z90","fraction_metric"],
          "joint":["score","area","rel_width","rel_height","edge","has_metric","z10","z50","z90","fraction_metric","native_point","native_range"]}


def public_features(top):
    if top is None:return None
    x0,y0,x1,y1=top["xyxy"];qs=top["metric_quantiles"]
    trial=top["trials"][0] if top["trials"] else {}
    goal=trial.get("native",{}).get("goal")
    return dict(score=top["confidence"],area=top["mask_pixels"]/(640*480),rel_width=(x1-x0)/640,
           rel_height=(y1-y0)/480,edge=float(min(x0,y0,640-x1,480-y1)<2),
           has_metric=float(qs is not None),z10=qs[0] if qs else 5.,z50=qs[1] if qs else 5.,z90=qs[2] if qs else 5.,
           fraction_metric=top["valid_pixels"]/max(1,top["mask_pixels"]),native_point=float(goal is not None),
           native_range=min(5.,float(np.linalg.norm(goal["camera_xyz"][:2]))) if goal else 5.)


def truth(view,complete):
    # Keep incompletely identified masks negative only if their *location*
    # already precludes stopping; otherwise return an explicit unknown.
    if not view["stop_legal"]:return 0
    det=view["top"]
    if det is None:return 0
    if any(q["iou"]>=.5 for q in det["legal"]):return 1
    return 0 if complete else None


def rows(d,fold,plan,labels):
    found=[]
    for i,c in enumerate(plan["rows"]):
        if c["fold"]!=fold:continue
        p=d/f'{i:03d}_{c["scene"]}.json'
        while not p.exists():time.sleep(5)
        z=json.loads(p.read_text())
        if z["status"]!="bound":continue
        for arm,view in z["views"].items():
            # The episode-start sentinel was sampled at a different distance distribution.
            group="far_start" if arm=="episode_start" else "station"
            if not view["achieved"]:continue
            x=public_features(view["top"])
            row=dict(uid=z["uid"],scene=z["scene"],category=z["category"],arm=arm,group=group,x=x)
            if labels:
                row.update(location=int(view["stop_legal"]),joint=truth(view,z["complete"]))
            found.append(row)
    return found


def fit(train):
    models={}
    for target in ("location","joint"):
        subset=[q for q in train if q["group"]=="station" and q["x"] is not None and q[target] is not None]
        freq=Counter(q["scene"] for q in subset)
        w=np.array([1/freq[q["scene"]] for q in subset]);w=w*len(w)/max(w.sum(),1.)
        y=np.array([q[target] for q in subset])
        for model,fn in FEATURES.items():
            if not len(y):models[target+"/"+model]=None;continue
            x=np.array([[q["x"][k] for k in fn] for q in subset])
            center=np.average(x,axis=0,weights=w)
            scale=np.maximum(np.sqrt(np.average((x-center)**2,axis=0,weights=w)),1e-5)
            if len(set(y))<2:
                models[target+"/"+model]=dict(constant=(float(y.sum())+.5)/(len(y)+1));continue
            est=LogisticRegression(C=1.,max_iter=1000,solver="lbfgs",random_state=419)
            est.fit((x-center)/scale,y,sample_weight=w)
            models[target+"/"+model]=dict(names=fn,center=center.tolist(),scale=scale.tolist(),coef=est.coef_[0].tolist(),intercept=est.intercept_[0])
    return models


def predict(model,x):
    if x is None or model is None:return None
    if "constant" in model:return model["constant"]
    v=np.array([x[k] for k in model["names"]])
    t=np.dot((v-model["center"])/model["scale"],model["coef"])+model["intercept"]
    return float(1/(1+np.exp(-np.clip(t,-40.,40.))))


def run(source,out):
    out.mkdir(exist_ok=False,parents=True)
    plan=json.loads((source/"design.json").read_text())
    save(out/"design.json",dict(code=digest(Path(__file__)),camera_plan=digest(source/"design.json"),
        features=FEATURES,fit="Achieved within-station training views with a box, each scene has equal total weight. Fixed z-standardization and L2 logistic C=1; no model selection. Fit separately for STOP location and STOP jointly with a mask matching a legal instance (IoU>=.5). No detector output yields abstain. Held-out development scenes and original far-start control are scored after model freeze.",
        analyses="Conditional Brier, AP and AUC given a predicted box. For thresholds .80/.95 count correct and incorrect stops and missed opportunities on all achieved views, including absent boxes. No use of GT, instance identity, camera choice, task category, scene or world XYZ in features. Retrospective diagnosis; engineered sampling changes class prevalence."))
    train=rows(source,"train",plan,True);models=fit(train)
    save(out/"frozen.json",dict(models=models,trained_n=len(train),scene_count=len({q["scene"] for q in train})))
    dev=rows(source,"dev",plan,False)
    forecasts=[dict(uid=q["uid"],arm=q["arm"],pred={k:predict(m,q["x"]) for k,m in models.items()}) for q in dev]
    save(out/"blinded_scores.json",forecasts)
    labelled=rows(source,"dev",plan,True);metrics={}
    for group in ("station","far_start"):
        for rule in models:
            ykey=rule.split("/")[0]
            pairs=[]
            for q,f in zip(labelled,forecasts):
                if (q["uid"],q["arm"])!=(f["uid"],f["arm"]):raise ValueError("Cross-camera prediction")
                if q["group"]==group and q[ykey] is not None:pairs.append((q[ykey],f["pred"][rule]))
            valid=[v for v in pairs if v[1] is not None];y=np.asarray([k for k,v in valid]);sc=np.asarray([v for k,v in valid])
            counts={}
            for t in (.80,.95):
                counts[str(t)]=dict(correct_stop=sum(y==1 and p is not None and p>=t for y,p in pairs),
                  incorrect_stop=sum(y==0 and p is not None and p>=t for y,p in pairs),
                  missed=sum(y==1 and (p is None or p<t) for y,p in pairs))
            metrics[group+"/"+rule]=dict(n=len(pairs),label_positive=sum(y for y,p in pairs),with_box=len(valid),
                positive_with_box=int(y.sum()),brier=float(np.mean((sc-y)**2)) if len(y) else None,
                auc=float(roc_auc_score(y,sc)) if len(set(y))>1 else None,
                ap=float(average_precision_score(y,sc)) if len(set(y))>1 else None,decisions=counts)
    save(out/"development.json",labelled)
    save(out/"summary.json",dict(development_scenes=len({q["scene"] for q in dev}),frozen=digest(out/"frozen.json"),
                forecast=digest(out/"blinded_scores.json"),metrics=metrics))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.source,a.out)
