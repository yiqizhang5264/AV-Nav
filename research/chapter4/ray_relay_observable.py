"""Offline validation of predicted range re-entry on the same observed source rays."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter
from ray_relay import INVERSE_DEPTH,FOCAL
from voxel_context_source import put


def score(xx,yy,z,delta):
    dest=z-delta
    with np.errstate(divide="ignore",invalid="ignore"):
        u=320+(xx-320)*z/dest;v=240+(yy-240)*z/dest
    return ((dest>.5)&(dest<=4.75)&(u>=0)&(u<640)&(v>=0)&(v<480))


def forecast(mask,raw):
    inner=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
    full=inner&np.isfinite(raw)&(raw>5.)
    y,x=np.where(full)
    if not len(y):return None
    i=np.linspace(0,len(y)-1,min(1024,len(y)),dtype=int)
    xx=x[i,None];yy=y[i,None];truth=raw[y[i],x[i]][:,None]
    out={}
    for delta in (.25,.5,1.):
        actual=score(xx,yy,truth,delta).reshape(-1).astype(float)
        point=score(xx,yy,np.full_like(truth,5.),delta).mean(axis=1)
        cens=score(xx,yy,INVERSE_DEPTH[None,:],delta).mean(axis=1)
        out[str(delta)]=dict(actual=float(actual.mean()),point=float(point.mean()),censored=float(cens.mean()),
             point_brier=float(np.mean((point-actual)**2)),censored_brier=float(np.mean((cens-actual)**2)),
             point_fraction_absolute=float(abs(point.mean()-actual.mean())),censored_fraction_absolute=float(abs(cens.mean()-actual.mean())))
    return dict(censored_rays=int(len(x)),sampled=len(i),range_quantiles=np.percentile(truth,[0,25,50,75,100]).tolist(),forecasts=out)


def summarize(data):
    result={}
    for delta in (".25",".5","1.0"):
        key=str(float(delta));subset=[r["ray_truth"]["forecasts"][key] for r in data]
        scores={f:float(np.mean([s[f] for s in subset])) for f in subset[0]} if subset else {}
        if subset:
            ns=sorted({r["scene"] for r in data});pairs=[]
            for n in ns:
                sel=[r["ray_truth"]["forecasts"][key] for r in data if r["scene"]==n]
                pairs.append([sum(z["censored_brier"]-z["point_brier"] for z in sel),len(sel)])
            groups=np.array(pairs);rng=np.random.default_rng(612180)
            draws=groups[rng.integers(0,len(groups),size=(5000,len(groups)))].sum(axis=1)
            scores["delta_brier_ci"]=np.percentile(draws[:,0]/draws[:,1],[2.5,97.5]).tolist()
        result[key]=scores
    return result


def main(a):
    rows=[]
    if a.mode=="fit":
        feats=json.loads((a.fit/"fit_geometry.json").read_text());g={r["uid"]:r["group"] for r in json.loads(a.groups.read_text())}
        pop=len(feats)
        for r in feats:
            if r["status"]!="weak":continue
            uid=r["row_sha256"];p=a.src/(r["scene"]+"_"+str(r["row_index"]))/"stay.npz"
            rows.append((uid,r["scene"],g[uid],p))
    else:
        if not (a.src/"complete.json").is_file():raise ValueError("No closed endpoint cohort")
        truthful=json.loads(a.groups.read_text());pop=len(truthful)
        for r in truthful:
            if r["status"]!="weak":continue
            rows.append((r["uid"],r["scene"],r["source_group"],a.src/(r["scene"]+"_"+str(r["row_index"]))/"stay.npz"))
    observed=[]
    for uid,scene,legal,p in rows:
        packet=np.load(p);pred=forecast(packet["predicted_mask"],packet["depth"])
        if pred:observed.append(dict(uid=uid,scene=scene,group=legal,ray_truth=pred))
    assert all(r["ray_truth"]["forecasts"]["0.25"]["actual"]==0 for r in observed)
    a.out.mkdir(parents=True,exist_ok=False)
    put(a.out/"rows.json",observed)
    put(a.out/"summary.json",dict(population=pop,weak=len(rows),exposed=len(observed),group=Counter(r["group"] for r in observed),
        all=summarize(observed),legal=summarize([r for r in observed if r["group"]=="legal"])))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["fit","new"],required=True)
    p.add_argument("--fit",type=Path)
    for n in ("src","groups","out"):p.add_argument("--"+n,type=Path,required=True)
    main(p.parse_args())
