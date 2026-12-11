"""Source-only decision between an immediate query, one ordinary approach step, and native continuation."""
import argparse
import json
from pathlib import Path

import numpy as np
from score_source_review import ARMS, assess
from source_pair import digest,save


REFERENCE="native_stay_or_forward"
DESIGN=dict(train="Registered fit288 only; all weak top masks; preserve original gate for strong masks.",
    evaluation="New 180 starts from 12 previously studied development scenes; no new-start outcomes before action lock. Same registered five comparator policies.",
    arms=list(ARMS),reference=REFERENCE,bootstrap="100 scene bootstrap resamples; lower decile of expected paired utility gain versus cheap direct control; positive support required",
    utility="any legal confirmed endpoint minus zero-overlap accept minus (actions+calls)/50; partial legal overlap contributes zero with optimistic/pessimistic sensitivity. This is a visual decision utility, not navigation success.",
    inputs=["raw detector confidence","proposed mask area fraction","mask valid metric depth fraction","mask saturated fraction"],
    modes=["no_features","score","rgbd"],penalty=8.,intercept_penalty=2.,seed=617,
    source_feature_rule="Normalized deployed depth codes <=0 are missing, >=1 are saturated, (0,1) have measured range. Camera pose, goal maps, category counts, and following frames are unavailable to the selector.")


def features(score,mask,normalized):
    m=np.asarray(mask).astype(bool)
    z=np.asarray(normalized).squeeze()
    if z.shape!=m.shape or z.shape!=(480,640) or not m.any():
        raise ValueError("Ill-formed native source mask/depth")
    z=z[m]
    if np.any(np.isfinite(z) & ((z<0)|(z>1))):raise ValueError("Expected normalized sensor depth")
    return [float(score),float(m.mean()),float(((z>0)&(z<1)).mean()),float((z>=1).mean())]


def design_matrix(v,mode):
    a=np.asarray(v,dtype=float)
    cols=[np.ones(len(a))]
    if mode in ("score","rgbd"):
        cols.append((a[:,0]-.5)*2)
    if mode=="rgbd":
        cols.extend([np.sqrt(a[:,1]),a[:,2],a[:,3]])
    return np.stack(cols,axis=1)


def utility(r):
    return r["any_legal"]-r["zero"]-.02*(r["cost"]+r["calls"])


def fit(rows,mode):
    x=design_matrix([r["features"] for r in rows],mode)
    scenes=sorted({r["scene"] for r in rows})
    s=np.array([scenes.index(q["scene"]) for q in rows])
    gains=np.array([[utility(q["results"][a])-utility(q["results"][REFERENCE]) for a in ARMS] for q in rows])
    penalty=np.eye(x.shape[1])*DESIGN["penalty"]
    penalty[0,0]=DESIGN["intercept_penalty"]
    rng=np.random.default_rng(DESIGN["seed"])
    coefficients=[]
    for _ in range(100):
        weights=np.bincount(rng.integers(0,len(scenes),len(scenes)),minlength=len(scenes))[s]
        w=x.T*weights
        coefficients.append(np.linalg.solve(w@x+penalty,w@gains).tolist())
    return coefficients


def choose(coefficients,mode,feature):
    if feature[0]>=.8:return REFERENCE
    x=design_matrix([feature],mode)[0]
    boot=np.einsum("i,sij->sj",x,np.asarray(coefficients))
    lower=np.quantile(boot,.10,axis=0)
    idx=int(np.argmax(lower))
    return ARMS[idx] if lower[idx]>1e-10 else REFERENCE


def train(runs,archive,out):
    src=runs/"ch4_source_views_20261211_f288"
    out.mkdir(parents=True,exist_ok=True)
    register=out/"design.json"
    if not register.exists():save(register,DESIGN)
    if json.loads(register.read_text())!=DESIGN:raise ValueError("Source decision design changed")
    source=json.loads((src/"protocol.json").read_text())
    ids={v["row_sha256"] for v in source["samples"]}
    spec=json.loads((archive/"protocol.json").read_text())
    if spec["sha"]["fit288"]!=digest(src/"outcomes.jsonl"):raise ValueError("Different fit sample")
    rows=[]
    input_files={}
    for r in map(json.loads,(src/"outcomes.jsonl").open()):
        uid=r["row_sha256"]
        ids.remove(uid)
        if not r["acquired"]:continue
        score=r["branches"]["stay"]["detections"][0]["confidence"]
        if score>=.8:continue
        path=src/f'{r["scene"]}_{r["row_index"]}'/"stay.npz"
        with np.load(path) as d:
            raw=d["depth"]
            feat=features(score,d["predicted_mask"],np.clip((raw-.5)/4.5,0.,1.))
        used={}
        for arm in ("stay","forward"):
            f=archive/"reviews"/f"fit288_{uid}_{arm}.json"
            used[arm]=json.loads(f.read_text())
            if used[arm]["row_sha256"]!=uid or used[arm]["seed"]!=173:raise ValueError("Fit review identity changed")
            input_files[f.name]=digest(f)
        rows.append(dict(uid=uid,scene=r["scene"],features=feat,results={a:assess(r,used,a) for a in ARMS}))
    if ids:raise ValueError("Missing source registrations")
    models={mode:fit(rows,mode) for mode in DESIGN["modes"]}
    save(out/"model.json",dict(design_sha=digest(register),source_sha=spec["sha"]["fit288"],code_sha=digest(Path(__file__)),
         training_inputs=input_files,n=len(rows),models=models))
    folds={}
    for scene in sorted({r["scene"] for r in rows}):
        tr=[r for r in rows if r["scene"]!=scene]
        valid=[r for r in rows if r["scene"]==scene]
        models={m:fit(tr,m) for m in DESIGN["modes"]}
        for r in valid:
            folds[r["uid"]]=dict(scene=scene,selected={m:choose(models[m],m,r["features"]) for m in models},
                                 arms=r["results"])
    save(out/"fit_oof.json",dict(registered=288,weak=len(rows),cases=folds))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("runs","archive","out"):p.add_argument(k,type=Path)
    a=p.parse_args()
    train(a.runs,a.archive,a.out)
