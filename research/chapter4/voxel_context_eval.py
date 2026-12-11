"""Compare candidate semantic scores using frozen scene-held-out predictions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler

ARMS = {
    "detector": (),
    "roi": ("roi_word",),
    "context": ("room", "region", "neighbors"),
    "roi_context": ("roi_word", "room", "region", "neighbors"),
    "roi_context_fine": ("roi_word", "room", "region", "neighbors", "fine_word"),
}


def keyed(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    d = {r["row_sha256"]:r for r in rows}
    if len(d) != len(rows):
        raise ValueError("Duplicate row identity")
    return d


def heldout_predictions(x, cats, y, scenes):
    pred = np.full(len(y),np.nan)
    for scene in np.unique(scenes):
        test = scenes == scene
        train = ~test
        if np.unique(y[train]).size != 2:
            raise ValueError("A training fold lacks one label")
        norm = StandardScaler().fit(x[train])
        xx = np.column_stack([norm.transform(x), cats])
        clf = LogisticRegression(C=1, max_iter=2000, solver="lbfgs")
        clf.fit(xx[train],y[train])
        pred[test] = clf.predict_proba(xx[test])[:,1]
    return pred


def evaluate(rows):
    y = np.asarray([int(r["iou"]>=.5) for r in rows])
    categories = sorted({r["category"] for r in rows})
    cats = np.asarray([[int(r["category"]==c) for c in categories] for r in rows])
    scenes = np.asarray([r["scene"] for r in rows])
    identities = np.unique(scenes)
    den = np.array([(scenes==s).sum() for s in identities])
    res, errors, details = {}, {}, {}
    for arm, features in ARMS.items():
        x = []
        for r in rows:
            conf = np.clip(r["confidence"],1e-4,1-1e-4)
            x.append([np.log(conf/(1-conf))]+[r["scores"][k] for k in features])
        p = heldout_predictions(np.asarray(x),cats,y,scenes)
        details[arm] = p.tolist()
        e = (p-y)**2
        errors[arm] = e
        res[arm] = dict(brier=float(e.mean()),AP=float(average_precision_score(y,p)),
                        log_loss=float(log_loss(y,p,labels=[0,1])),
                        equal_scene_brier=float(np.mean([e[scenes==s].mean() for s in identities])))
    rng = np.random.default_rng(121211)
    samples = rng.integers(0,len(identities),size=(5000,len(identities)))
    comparisons = {}
    for left,right in [("roi","detector"),("context","detector"),("roi_context","roi"),("roi_context","detector"),
                       ("roi_context_fine","roi_context")]:
        de = errors[left]-errors[right]
        cluster_sums = np.asarray([de[scenes==s].sum() for s in identities])
        dist = cluster_sums[samples].sum(axis=1)/den[samples].sum(axis=1)
        means = cluster_sums/den
        comparisons[left+"_minus_"+right] = dict(delta_brier=float(de.mean()),
            cluster_ci=np.percentile(dist,[2.5,97.5]).tolist(), scene_equal_delta=float(means.mean()),
            scene_equal_ci=np.percentile(means[samples].mean(axis=1),[2.5,97.5]).tolist())
    return dict(n=len(y), scenes=len(identities),positive=int(y.sum()),metrics=res,comparisons=comparisons,
                counts_by_category={c:dict(n=int(cats[:,i].sum()),positive=int(y[cats[:,i]==1].sum())) for i,c in enumerate(categories)}),details


def main(args):
    src=args.features
    seal=json.loads((src/"seal.json").read_text())
    if hashlib.sha256((src/"features.jsonl").read_bytes()).hexdigest()!=seal["feature_sha256"]:
        raise ValueError("Source features differ from the seal")
    feats=keyed(src/"features.jsonl")
    gt=keyed(args.data/"outcomes.jsonl")
    if set(feats)!=set(gt) or len(feats)!=288:
        raise ValueError("Fit cohort identity mismatch")
    counts=Counter()
    used=[]
    for k, r in feats.items():
        ep=gt[k]
        if (r["scene"],r["row_index"],r["category"])!=(ep["scene"],ep["row_index"],ep["category"]):
            raise ValueError("Mismatch on scene, source index or category")
        if r["status"]=="no_saved_cue":
            if ep["acquired"]:
                raise ValueError("Acquired source missing its record")
            counts["no_source_cue"]+=1
            continue
        if r["status"]!="usable":
            counts[r["status"]]+=1
            continue
        ss=ep["branches"]["stay"]
        d=ss["detections"][0]
        if ss["rgb_sha256"]!=r["source_rgb"] or abs(d["confidence"]-r["confidence"])>1e-6:
            raise ValueError("Ground truth source identity mismatch")
        r=dict(r,iou=max((x["mask_iou"] for x in d["gt"]),default=0))
        counts["matched" if r["iou"]>=.5 else "zero" if r["iou"]==0 else "partial"]+=1
        used.append(r)
    args.out.mkdir(parents=True,exist_ok=False)
    stats={}
    predictions={}
    for key, rows in [("clean",[r for r in used if r["iou"]==0 or r["iou"]>=.5]),("all",used)]:
        stats[key],p=evaluate(rows)
        predictions[key]=[dict(row_sha256=r["row_sha256"],scene=r["scene"],category=r["category"],iou=r["iou"],
                               oof={arm:v[i] for arm,v in p.items()}) for i,r in enumerate(rows)]
    import sklearn
    (args.out/"results.json").write_text(json.dumps(dict(status=counts,fold_source_sha256=seal["feature_sha256"],
        groups=stats,numpy=np.__version__,sklearn=sklearn.__version__),indent=2,allow_nan=False))
    (args.out/"predictions.json").write_text(json.dumps(predictions,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("data","features","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
