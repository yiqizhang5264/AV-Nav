"""Unblind fixed ray rankings and actual camera endpoints, keeping all registered starts."""
import argparse
from collections import Counter,defaultdict
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import minimum_filter,maximum_filter
from sklearn.metrics import roc_auc_score

from range_owner_predict import ARMS
from range_surface_owners import FOLDS,HELPERS
from range_source_identity import verified,ARCHIVE
from voxel_context_source import digest,put


def weight_metrics(w,y,valid):
    above=w>=np.quantile(w,.75)
    known=w[valid]
    target=y[valid]
    # Include ties at the cutoff. Flat weights therefore recover full-frame prevalence.
    return dict(known_mass=float(known.sum()/w.sum()),positive_mass=float(w[y&valid].sum()/w.sum()),
        known_precision=float((known*target).sum()/known.sum()) if len(known) else None,
        top_quartile_known=int((above&valid).sum()),
        top_quartile_precision=float(y[above&valid].mean()) if (above&valid).any() else None,
        auc=float(roc_auc_score(target,known)) if len(set(target.tolist()))==2 else None)


def scene_interval(rows,field,left,right):
    known=[r for r in rows if r["metrics"][left][field] is not None and r["metrics"][right][field] is not None]
    if not known:return dict(n=0)
    per_scene=defaultdict(list)
    for r in known:
        per_scene[r["scene"]].append(r["metrics"][left][field]-r["metrics"][right][field])
    sums=np.asarray([[sum(v),len(v)] for v in per_scene.values()])
    rng=np.random.default_rng(612581)
    draw=sums[rng.integers(0,len(sums),size=(5000,len(sums)))].sum(axis=1)
    return dict(n=len(known),scenes=len(sums),left=float(np.mean([r["metrics"][left][field] for r in known])),
        right=float(np.mean([r["metrics"][right][field] for r in known])),
        difference=float(sums[:,0].sum()/sums[:,1].sum()),ci=np.percentile(draw[:,0]/draw[:,1],[2.5,97.5]).tolist())


def selected(case,choices,legal):
    arms={}
    for model,requested in choices.items():
        candidates=[(n,b) for n,b in case["branches"].items() if b["commands"]==requested["commands"]]
        if not candidates:
            arms[model]=dict(captured=False,commands=requested["commands"])
            continue
        name,b=next(((n,b) for n,b in candidates if n==requested["name"]),candidates[0])
        det=b["detections"][0] if b["detections"] else None
        overlap=next((q["mask_iou"] for q in det["gt"] if q["instance"]==legal),0.) if det and legal is not None else 0.
        arms[model]=dict(captured=True,arm=name,commands=requested["commands"],reached=b["achieved"],
             same=bool(b["achieved"] and overlap>=.5),strong_same=bool(b["achieved"] and overlap>=.5 and det["confidence"]>=.8),
             false_strong=bool(b["achieved"] and det and det["confidence"]>=.8 and not any(x["mask_iou"]>0 for x in det["gt"])),
             travel=sum(s["moved_m"] for s in b["motions"]))
    return arms


def action_stats(rows,left,right):
    total=Counter()
    for r in rows:
        x,y=r[left],r[right]
        total["n"]+=1
        distinct=x["commands"]!=y["commands"]
        total["different"]+=distinct
        total["extra_commands"]+=len(x["commands"])-len(y["commands"])
        if not x["captured"] or not y["captured"]:continue
        total["both_captured"]+=1
        total["captured_changes"]+=distinct
        for field in ("reached","same","strong_same","false_strong"):
            total[field+"_gain"]+=bool(x[field] and not y[field])
            total[field+"_loss"]+=bool(y[field] and not x[field])
    return total


def main(a):
    while not (a.pred/"seal.json").is_file():
        if not a.wait:raise ValueError("No sealed weights")
        time.sleep(15)
    s=json.loads((a.pred/"seal.json").read_text())
    verified(a.pred/"rows.json",s["forecast_sha"])
    for k,d in HELPERS.items():verified(a.helpers/k,d)
    sys.path.insert(0,str(a.helpers))
    import cloud_point_mesh as c
    meta={}
    trials={}
    for fold,(suffix,_) in FOLDS.items():
        root=a.runs/("ch4_source_views_20261211_"+suffix)
        verified(root/"outcomes.jsonl",ARCHIVE[fold][1])
        for r in json.loads((root/"protocol.json").read_text())["samples"]:
            meta[r["row_sha256"]]=r
        for r in map(json.loads,(root/"outcomes.jsonl").open()):
            trials[r["row_sha256"]]=(r,root)
    preds=json.loads((a.pred/"rows.json").read_text())
    if len(preds)!=s["n"] or set(meta)!={r["uid"] for r in preds}:raise ValueError("Registration mismatch")
    trust={r["uid"]:r for r in map(json.loads,a.ownership.open())}
    if set(trust)!={r["uid"] for r in preds if r.get("n_saturated",0)>0}:raise ValueError("Mesh saturation panel differs")
    final=[]
    byscene=defaultdict(list)
    for r in preds:
        uid=r["uid"];case,root=trials[uid];o=dict(uid=uid,fold=r["fold"],scene=r["scene"],status=r["status"])
        final.append(o)
        if r["status"]!="weak":continue
        origin=case["branches"]["stay"]["detections"][0];top=max((q["mask_iou"] for q in origin["gt"]),default=0.)
        legal=next((q["instance"] for q in origin["gt"] if q["mask_iou"]>=.5),None)
        group="legal" if legal is not None else "partial" if top>0 else "zero"
        o.update(group=group,source_id=legal,n_saturated=r["n_saturated"],pools={})
        for pool,choices in r["choices"].items():o["pools"][pool]=selected(case,choices,legal)
        if r["n_saturated"] and trust[uid]["accepted"]:
            byscene[r["scene"]].append((r,o))
    for scene,lst in sorted(byscene.items()):
        sm=meta[lst[0][0]["uid"]]
        mesh=c.SemanticScene((a.scene_root/sm["scene_path"]).parent,scene)
        for pred,o in lst:
            uid=pred["uid"];case,root=trials[uid];ep=meta[uid]
            p=a.pred/(uid+".npz");verified(p,pred["ray_sha"])
            with np.load(p) as record:
                coords=record["yx"];weights=record["weights"]
            ref,depth,ids,check=c.frame(case,"stay",root,mesh,{ep["row_index"]:ep})
            if not check["passed"]:raise ValueError("Accepted pose failed re-render")
            y,x=coords.T
            cell=ids[y,x]
            reliable=np.isin(cell,list(mesh.names)) & (minimum_filter(ids,size=3)[y,x]==maximum_filter(ids,size=3)[y,x])
            valid=reliable&np.isfinite(ref[y,x])&np.isfinite(depth[y,x])&(np.abs(ref[y,x]-depth[y,x])<=.05)
            same=(cell==o["source_id"]) if o["source_id"] is not None else np.isin(cell,[int(k) for k in case["branches"]["stay"]["legal_pixels"]])
            original=trust[uid]["physical"]
            if valid.sum()!=original["trusted"] or (same&valid).sum()!=(original["matched"] if o["source_id"] is not None else original["legal"]):
                raise ValueError("Original calibrated ray counts failed reproduction")
            o["known_rays"]=int(valid.sum());o["source_target_rays"]=int((same&valid).sum())
            o["metrics"]={model:weight_metrics(weights[i],same,valid) for i,model in enumerate(ARMS)}
        del mesh
        gc.collect()
    a.out.mkdir(parents=True,exist_ok=False)
    put(a.out/"rows.json",final)
    result={}
    for fold in FOLDS:
        group=[r for r in final if r["fold"]==fold]
        weak=[r for r in group if r["status"]=="weak"]
        stats={"registered":len(group),"weak":len(weak),"exposed":sum(r["n_saturated"]>0 for r in weak)}
        for label in ("legal","partial","zero"):
            audited=[r for r in weak if r["group"]==label and "metrics" in r]
            cond={}
            for left,right in [("center_rgb_range","flat"),("center_rgb_range","center"),("center_rgb_range","center_rgb"),("center","flat")]:
                cond[left+"_minus_"+right]={k:scene_interval(audited,k,left,right)
                    for k in ("known_precision","top_quartile_precision","auc","known_mass","positive_mass")}
            stats[label]=dict(calibrated=len(audited),contrasts=cond)
        for pool in ("relay","camera14"):
            stats[pool]={left+"_minus_"+right:action_stats([r["pools"][pool] for r in weak],left,right)
                for left,right in [("center_rgb_range","flat"),("center_rgb_range","center"),("center","flat")]}
        result[fold]=stats
    put(a.out/"summary.json",dict(predictions=s["forecast_sha"],ownership=digest(a.ownership.read_bytes()),groups=result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("pred","runs","ownership","helpers","scene-root","out"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--wait",action="store_true")
    main(p.parse_args())
