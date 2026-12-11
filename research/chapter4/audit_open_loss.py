"""Independently recompute existing open-cohort probability scores and conditional camera decision accounting."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


def read(path):return json.loads(path.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root,checkout,out):
    sys.path.insert(0,str(checkout))
    query=importlib.import_module("query_motion_policy")
    choices=read(root/"query_motion01/model.json")
    oof=read(root/"query_motion01/fit_oof.json")["cases"]
    protocol={"prices":[.01,.02,.05],"scope":"Previously opened fit288, dev60 and 407 only; fixed decision rules and prices. No information from prospective 180.",
              "query_code":digest(checkout/"query_motion_policy.py"),"instance_score":digest(checkout/"instance_decision_value.py")}
    result={}
    for fold,ifile,suffix in [("fit288","fit_oof","f288"),("dev60","dev60","g60"),("new407","407_measured_value","h407")]:
        inst=read(root/"instance_value01"/(ifile+".json"))
        vals=[r for r in inst["records"] if r["acquired"] and r["source_label"] is not None]
        y=np.array([r["source_label"] for r in vals]); score={}
        for arm in ("selected","cheap","source","direct"):
            def name(r):
                return r["decision"][arm] if arm in ("selected","cheap") else ("stay" if arm=="source" else "forward")
            p=np.array([r["views"][name(r)]["p_after"] for r in vals])
            brier=float(((y-p)**2).mean())
            if not np.isclose(brier,inst["summary"]["outcomes"][arm]["brier"]):raise ValueError("Brier recomputation mismatch")
            score[arm]=dict(n=len(vals),mean_pred=float(p.mean()),positive_rate=float(y.mean()),brier=brier,
                            threshold_correct=int(((p>=.5)==y).sum()))
        rows=read(root/"source_weak_scores01"/(fold+"_rows.json"))
        registered=root.parent/("ch4_source_views_20261211_"+suffix)
        source={r["row_sha256"]:r for r in map(json.loads,(registered/"outcomes.jsonl").open())}
        accum={}
        for row in rows:
            k=row["uid"];raw=source[k]
            if not raw["acquired"] or row["source_score"]>=.8:continue
            if fold=="fit288":method=oof[k]["selected"]
            else:
                path=registered/f'{raw["scene"]}_{raw["row_index"]}'/"stay.npz"
                with np.load(path) as z:
                    f=query.features(row["source_score"],z["predicted_mask"],np.clip((z["depth"]-.5)/4.5,0.,1.))
                method={m:query.choose(choices["models"][m],m,f) for m in choices["models"]}
            for label in (*query.ARMS,*choices["models"]):
                picked=method.get(label,label)
                pred=row["results"][picked];base=row["results"][query.REFERENCE]
                track=accum.setdefault(label,dict(counts=Counter(),selections=Counter(),scene_delta={}))
                track["selections"][picked]+=1
                a=track["counts"]
                a["n"]+=1
                for what in ("any_legal","correct","zero","ambiguous","cost","calls"):
                    a[what]+=pred.get(what,0)
                    a["delta_"+what]+=pred.get(what,0)-base.get(what,0)
                delta=query.utility(pred)-query.utility(base)
                track["scene_delta"].setdefault(raw["scene"],[]).append(delta)
        for label,d in accum.items():
            a=d["counts"]
            d["mean_utility_delta"]=(a["delta_any_legal"]-a["delta_zero"]-.02*(a["delta_cost"]+a["delta_calls"]))/a["n"]
            d["sensitivity"]={f"actions={ap}/queries={qp}":
                (a["delta_any_legal"]-a["delta_zero"]-ap*a["delta_cost"]-qp*a["delta_calls"])/a["n"]
                for ap in (.01,.02,.05) for qp in (.01,.02,.05)}
            scenes=d.pop("scene_delta")
            blocks=np.asarray([(len(v),sum(v)) for _,v in sorted(scenes.items())],dtype=float)
            sampled=np.random.default_rng(718).integers(0,len(blocks),size=(5000,len(blocks)))
            totals=blocks[sampled].sum(axis=1)
            d["scene_cluster_paired_delta95"]=np.quantile(totals[:,1]/totals[:,0],[.025,.975]).tolist()
            ds=[float(np.mean(x)) for x in scenes.values()]
            d["scene_direction"]=Counter("positive" if x>1e-10 else ("negative" if x< -1e-10 else "zero") for x in ds)
        result[fold]=dict(instance=score,excluded=inst["summary"]["counts"],query_on_weak_only=accum,
                          instance_artifact_sha=digest(root/"instance_value01"/(ifile+".json")),
                          observed_query_sha=digest(root/"source_weak_scores01"/(fold+"_rows.json")))
    out.mkdir(exist_ok=False)
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    (out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("completed 3 previously opened cohorts")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","checkout","out"):p.add_argument(n,type=Path)
    a=p.parse_args();main(a.root,a.checkout,a.out)
