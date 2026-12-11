"""Test for conditional association of native depth saturation with source mask identity."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt, minimum_filter
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from ray_relay_calibrate import DEV_MANIFEST, FIT_PROTOCOL
from ray_tail_reanalysis import COHORTS
from ray_relay_fit_replay import bounds, measured_interval
from voxel_context_source import digest, put


CATEGORIES = ("bed","chair","plant","sofa","toilet","tv_monitor")
MODELS = {
    "score": ("score",),
    "saturation": ("saturated",),
    "adjusted": ("score","log_mask","log_box","category"),
    "adjusted_saturation": ("score","log_mask","log_box","category","saturated"),
}
CONTEXT_MODELS = {
    "adjusted": MODELS["adjusted"],
    "equal_inside": (*MODELS["adjusted"], "equal_inside"),
    "outside": (*MODELS["adjusted"], "outside"),
    "both": (*MODELS["adjusted"], "equal_inside", "outside"),
}
COMPARISONS = [("adjusted_saturation","adjusted")]
ARCHIVE = dict(COHORTS, fit288=(FIT_PROTOCOL,
               "6ad9360a703d5f9d5dc73e3ad8f345e4473b838a3fc3391cf165b8d0f2883684", 288))


def verified(path, expected):
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"Input changed: {path}")


def equal_area_saturation(mask, inner, depth_norm):
    """Compare interior to the same number of nearest exterior pixels, then subsample identically."""
    inside = np.flatnonzero(inner)
    outside = np.flatnonzero(~mask)
    n = min(len(inside),len(outside))
    if n==0:
        return dict(equal_inside=0,outside=0,paired_pixels=0)
    # Freeze a row-major order for equal-distance ties around the object.
    exterior_dist = distance_transform_edt(~mask).ravel()[outside]
    shell = np.sort(outside[np.argsort(exterior_dist,kind="stable")[:n]])
    sample = np.linspace(0,n-1,min(1024,n),dtype=int)
    interior = inside[np.linspace(0,len(inside)-1,n,dtype=int)]
    return dict(equal_inside=int(np.any(depth_norm.ravel()[interior[sample]]==1.)),
                outside=int(np.any(depth_norm.ravel()[shell[sample]]==1.)), paired_pixels=len(sample))


def features(mask, depth_norm, det, context=False):
    conf = np.clip(det["confidence"], 1.e-6, 1-1.e-6)
    x0,y0,x1,y1 = det["xyxy"]
    inner = minimum_filter(mask.astype(np.uint8), size=11, mode="constant", cval=1)>0
    saturated = np.count_nonzero(inner & (depth_norm==1.))
    f=dict(score=float(np.log(conf/(1-conf))), saturated=int(saturated>0),mask_pixels=int(mask.sum()),
                log_mask=float(np.log1p(mask.sum())), log_box=float(np.log1p(max(0.,(x1-x0)*(y1-y0)))),
                inner_pixels=int(inner.sum()), saturated_pixels=saturated, confidence=float(conf))
    if context:
        f.update(equal_area_saturation(mask,inner,depth_norm))
    return f


def archive(root, label, context):
    proto_sha,outcome_sha,n = ARCHIVE[label]
    verified(root/"protocol.json", proto_sha)
    verified(root/"outcomes.jsonl", outcome_sha)
    trials = [json.loads(line) for line in (root/"outcomes.jsonl").open()]
    if len(trials)!=n or len({r["row_sha256"] for r in trials})!=n:
        raise ValueError("Inconsistent archive size")
    counts = Counter()
    rows = []
    for t in trials:
        if not t["acquired"]:
            counts["no_cue"]+=1
            continue
        obs = t["branches"]["stay"]
        det = obs["detections"][0]
        if det["confidence"]>=.8:
            counts["strong"]+=1
            continue
        counts["weak"]+=1
        prefix = t["prefix"][-1]
        if prefix["rgb_sha256"] != obs["rgb_sha256"] or det["confidence"]!=prefix["target_boxes"][0]["confidence"]:
            raise ValueError("Source observation mismatch")
        path = root/f"{t['scene']}_{t['row_index']}"/"stay.npz"
        with np.load(path) as z:
            norm = (np.clip(z["depth"],.5,5.)-.5)/4.5
            f = features(z["predicted_mask"],norm,det,context)
        overlap = max((x["mask_iou"] for x in det["gt"]), default=0.)
        if context and overlap>=.5:
            obj=max(det["gt"],key=lambda g:g["mask_iou"])
            intersection=bounds(f["mask_pixels"],obj["pixels"],obj["mask_iou"])
            f["saturated_same_interval"]=measured_interval(f["mask_pixels"],intersection,f["saturated_pixels"])
        rows.append(dict(f, uid=t["row_sha256"], category=t["category"], scene=t["scene"],
                     rgb=prefix["rgb_sha256"], scan_turns=int(prefix["right_turns"]),
                     group="legal" if overlap>=.5 else ("partial" if overlap>0 else "zero")))
    return rows,counts


def matrix(rows, cols):
    arrays = []
    scale = []
    for col in cols:
        if col=="category":
            arrays.extend([[int(r["category"]==cat) for r in rows] for cat in CATEGORIES])
            scale.extend([False]*len(CATEGORIES))
        else:
            arrays.append([r[col] for r in rows])
            scale.append(col not in ("saturated","equal_inside","outside"))
    return np.asarray(arrays,dtype=float).T,np.array(scale,bool)


def fit_models(rows):
    ys = [int(r["group"]=="legal") for r in rows]
    fitted = {}
    for name,cols in MODELS.items():
        x,scale = matrix(rows,cols)
        avg,dev = np.zeros(x.shape[1]), np.ones(x.shape[1])
        avg[scale],dev[scale] = x[:,scale].mean(axis=0), x[:,scale].std(axis=0)
        dev[dev==0]=1.
        clf=LogisticRegression(C=1.,solver="lbfgs",max_iter=2000).fit((x-avg)/dev,ys)
        fitted[name]=dict(average=avg.tolist(),scale=dev.tolist(),weight=clf.coef_[0].tolist(),
                          intercept=float(clf.intercept_[0]))
    return fitted


def predict(rows, models):
    for name,cols in MODELS.items():
        x,_ = matrix(rows,cols)
        m=models[name]
        probabilities=expit((x-m["average"])/m["scale"] @ m["weight"] + m["intercept"])
        for r,p in zip(rows,probabilities):
            r.setdefault("predictions",{})[name]=float(p)


def score_population(rows):
    scenes=sorted({r["scene"] for r in rows})
    y=np.array([int(r["group"]=="legal") for r in rows])
    pred={m:np.array([r["predictions"][m] for r in rows]) for m in MODELS}
    summary={m:dict(brier=float(np.mean((p-y)**2)),mean=float(p.mean()),
                     average_precision=float(average_precision_score(y,p)) if y.any() else None)
             for m,p in pred.items()}
    ids=np.array([r["scene"] for r in rows])
    rng=np.random.default_rng(1212580)
    bootstrap=rng.integers(0,len(scenes),size=(5000,len(scenes)))
    differences={}
    for extended,base in COMPARISONS:
        d=(pred[extended]-y)**2-(pred[base]-y)**2
        totals=np.array([[d[ids==s].sum(),sum(ids==s)] for s in scenes])
        draws=totals[bootstrap].sum(axis=1)
        differences[extended+"_minus_"+base]=dict(brier=float(d.mean()),
               ci=np.percentile(draws[:,0]/draws[:,1],[2.5,97.5]).tolist())
    main_effect=next(iter(differences.values()))
    counts=Counter((r["group"],r["saturated"]) for r in rows)
    slices=Counter((r["category"],r["group"],r["saturated"]) for r in rows)
    rgb=Counter(r["rgb"] for r in rows)
    return dict(n=len(rows),scenes=len(scenes),positive=int(y.sum()),metrics=summary,
          brier_change=main_effect["brier"],cluster_ci=main_effect["ci"],comparisons=differences,
          source_counts=[dict(group=g,saturated=v,n=n) for (g,v),n in sorted(counts.items())],
          by_category=[dict(category=c,group=g,saturated=v,n=n) for (c,g,v),n in sorted(slices.items())],
          duplicated_rgb=sum(n-1 for n in rgb.values() if n>1), repeated_row_ids=len(rows)-len({r["uid"] for r in rows}),
          scan_turns=Counter(r["scan_turns"] for r in rows),empty_eroded=sum(r["inner_pixels"]==0 for r in rows))


def evaluate(rows):
    return {n:score_population(rr) for n,rr in [("all",rows),("exclude_partial",[r for r in rows if r["group"]!="partial"])] if rr}


def main(a):
    global MODELS,COMPARISONS
    if a.context:
        MODELS=CONTEXT_MODELS
        COMPARISONS=[("both","outside"),("outside","adjusted"),("equal_inside","adjusted"),("both","equal_inside")]
    if a.mode in ARCHIVE:
        rows,counts=archive(a.inputs,a.mode,a.context)
        if a.mode=="fit288":
            for s in sorted({r["scene"] for r in rows}):
                predict([r for r in rows if r["scene"]==s],fit_models([r for r in rows if r["scene"]!=s]))
            models=fit_models(rows)
        else:
            models=json.loads(a.model.read_text())
            predict(rows,models)
        a.out.mkdir(parents=True,exist_ok=False)
        if a.mode=="fit288":
            put(a.out/"model.json",models)
        put(a.out/"rows.json",rows)
        put(a.out/"summary.json",dict(status=counts,cohort=a.mode,scores=evaluate(rows),
            model_sha=digest(((a.out/"model.json") if a.mode=="fit288" else a.model).read_bytes())))
        return
    source=a.inputs/"source"
    registration=a.inputs/"registration/manifest.json"
    verified(registration,DEV_MANIFEST)
    reg={r["row_sha256"]:r for r in json.loads(registration.read_text())["rows"]}
    if a.mode=="lock180":
        while not (source/"ready.json").is_file():
            if not a.wait:raise ValueError("Incomplete public source set")
            time.sleep(20)
        seal=json.loads((source/"ready.json").read_text())
        verified(source/"sources.jsonl",seal["sources_sha256"])
        public=[json.loads(line) for line in (source/"sources.jsonl").open()]
        if len(public)!=180 or {r["row_sha256"] for r in public}!=set(reg):
            raise ValueError("Source identities do not match")
        rows,counts=[],Counter()
        for r in public:
            if not r["acquired"]:
                counts["no_cue"]+=1
                continue
            det=r["target_boxes"][0]
            if det["confidence"]>=.8:
                counts["strong"]+=1
                continue
            counts["weak"]+=1
            uid=r["row_sha256"]
            p=source/uid/r["source_arrays"]
            verified(p,r["npz_sha256"])
            with np.load(p) as z:
                f=features(z["predicted_mask"],z["depth_norm"],det,a.context)
            rows.append(dict(f,uid=uid,category=r["category"],scene=reg[uid]["scene"],
                             rgb=r["rgb_sha256"],scan_turns=r["scan_turns"]))
        predict(rows,json.loads(a.model.read_text()))
        a.out.mkdir(parents=True,exist_ok=False)
        put(a.out/"predictions.json",rows)
        put(a.out/"seal.json",dict(n=len(reg),status=counts,source_sha=seal["sources_sha256"],
            model_sha=digest(a.model.read_bytes()),pred_sha=digest((a.out/"predictions.json").read_bytes())))
        return
    while not (a.pred/"seal.json").is_file() or not (a.inputs/"endpoints/complete.json").is_file():
        if not a.wait:raise ValueError("Require frozen predictions and completed endpoint group")
        time.sleep(20)
    seal=json.loads((a.pred/"seal.json").read_text())
    verified(a.pred/"predictions.json",seal["pred_sha"])
    end=a.inputs/"endpoints"
    done=json.loads((end/"complete.json").read_text())
    verified(end/"outcomes.jsonl",done["sha"])
    outcomes={r["row_sha256"]:r for r in map(json.loads,(end/"outcomes.jsonl").open())}
    if set(outcomes)!=set(reg):raise ValueError("Endpoint identities differ from registered set")
    rows=json.loads((a.pred/"predictions.json").read_text())
    for r in rows:
        b=outcomes[r["uid"]]["branches"]["stay"]
        d=b["detections"][0]
        if abs(r["confidence"]-d["confidence"])>1e-5 or b["rgb_sha256"]!=r["rgb"]:
            raise ValueError("Source identity check failed at unblinding")
        overlap=max((q["mask_iou"] for q in d["gt"]),default=0.)
        r["group"]="legal" if overlap>=.5 else ("partial" if overlap>0 else "zero")
    a.out.mkdir(parents=True,exist_ok=False)
    put(a.out/"rows.json",rows)
    put(a.out/"summary.json",dict(n=180,status=seal["status"],scores=evaluate(rows),
        predicted_sha=seal["pred_sha"],endpoint_sha=done["sha"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=(*ARCHIVE,"lock180","score180"),required=True)
    for arg in ("inputs","out","model","pred"):
        p.add_argument("--"+arg,type=Path,required=arg in ("inputs","out"))
    p.add_argument("--wait",action="store_true")
    p.add_argument("--context",action="store_true")
    main(p.parse_args())
