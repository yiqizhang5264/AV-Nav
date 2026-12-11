"""Estimate right-censored near-tail mass from an ordinary subsequent RGB-D view."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter
from ray_relay import FOCAL,INVERSE_DEPTH
from ray_relay_observable import score
from voxel_context_source import digest,put


def pose(motions):
    yaw=tx=tz=0.
    for m in motions:
        op=m["action"]
        if op==1:
            tx+=m["moved_m"]*np.sin(yaw);tz+=m["moved_m"]*np.cos(yaw)
        elif op in (2,3):yaw+=np.radians(-30 if op==2 else 30)
        else:raise ValueError("Unsupported action")
    return yaw,tx,tz


def project_depth(dnorm,motions,source_mask):
    from math import sin,cos
    dd=dnorm*4.5+.5
    good=(dnorm>0)&(dnorm<1)&(dd<=4.75)
    y,x=np.nonzero(good);z=dd[y,x]
    yaw,tx,tz=pose(motions)
    dst_x=(x-320)*z/FOCAL;dst_y=(y-240)*z/FOCAL
    sx=dst_x*cos(yaw)+z*sin(yaw)+tx;sz=-dst_x*sin(yaw)+z*cos(yaw)+tz
    valid=sz>.01
    sx,sz,sy=sx[valid],sz[valid],dst_y[valid]
    uu=np.rint(320+FOCAL*sx/sz).astype(int);vv=np.rint(240+FOCAL*sy/sz).astype(int)
    valid=(uu>=0)&(uu<640)&(vv>=0)&(vv<480)
    record=np.full((480,640),np.inf)
    np.minimum.at(record,(vv[valid],uu[valid]),sz[valid])
    return record[source_mask]


def mass(rows,holdout=None):
    valid=[r for r in rows if r["scene"]!=holdout and r["achieved"]]
    if not valid:return [0.,0.]
    a=np.mean([[r["count_a"]/r["n"],r["count_b"]/r["n"]] for r in valid],axis=0)
    return a.tolist()


def distribution(w):
    edges=[5,5.25,5.75];quant=(np.arange(16)+.5)/16
    return np.r_[edges[0]+.25*quant,edges[1]+.50*quant,5.75/quant],np.repeat([w[0]/16,w[1]/16,(1-sum(w))/16],16)


def run(a):
    features=json.loads((a.fit/"fit_geometry.json").read_text())
    records=[json.loads(l) for l in (a.src/"outcomes.jsonl").read_text().splitlines()]
    by_id={x["row_sha256"]:x for x in records}
    sources=[];inputs={}
    for r in features:
        if r["status"]!="weak":continue
        uid=r["row_sha256"];folder=a.src/(r["scene"]+"_"+str(r["row_index"]))
        z=np.load(folder/"stay.npz");d=z["depth"];snorm=(np.clip(d,.5,5)-.5)/4.5
        inner=minimum_filter(z["predicted_mask"].astype(np.uint8),size=11,mode="constant",cval=1)>0
        keep=inner&(snorm==1)
        if not keep.any():continue
        br=by_id[uid]["branches"]["ahead4_aim"]
        m=br["motions"];assert br["commands"][:4]==[1]*4
        rr=dict(uid=uid,scene=r["scene"],row_index=r["row_index"],n=int(keep.sum()),achieved=bool(br["achieved"]),
                count_a=0,count_b=0,recovered=0,validation_errors=None)
        yy,xx=np.nonzero(keep)
        if rr["achieved"]:
            d2=np.load(folder/"ahead4_aim.npz")["depth"]
            dn=(np.clip(d2,.5,5)-.5)/4.5
            predicted=project_depth(dn,m,keep)
            obtained=np.isfinite(predicted)&(predicted>5)&(predicted<=5.75)
            rr.update(count_a=int((obtained&(predicted<=5.25)).sum()),count_b=int((obtained&(predicted>5.25)).sum()),
                      recovered=int(obtained.sum()))
            # Privileged source values first accessed for validation after ordinary reprojected ranges were assigned.
            if obtained.any():
                err=np.abs(predicted[obtained]-d[yy[obtained],xx[obtained]])
                rr["validation_errors"]=dict(n=len(err),under_10cm=int((err<=.1).sum()),median=float(np.median(err)),
                                             p90=float(np.percentile(err,90)))
        use=(d[yy,xx]>5)&np.isfinite(d[yy,xx])
        yy,xx=yy[use],xx[use]
        sample=np.linspace(0,len(xx)-1,min(1024,len(xx)),dtype=int)
        inputs[uid]=(xx[sample,None],yy[sample,None],d[yy[sample],xx[sample]][:,None])
        sources.append(rr)
    fits=mass(sources);pred=[];foldmeta={}
    for r in sources:
        xx,yy,zt=inputs[r["uid"]]
        if not len(xx):continue
        w=mass(sources,r["scene"]);other,weights=distribution(w);foldmeta[r["scene"]]=w
        row=dict(uid=r["uid"],scene=r["scene"],arms={})
        for d in (.25,.5,1.):
            truth=score(xx,yy,zt,d)[:,0].astype(float)
            plain=score(xx,yy,INVERSE_DEPTH[None,:],d).mean(axis=1)
            updated=score(xx,yy,other[None,:],d)@weights
            row["arms"][str(d)]=dict(actual=float(truth.mean()),original=float(plain.mean()),calibrated=float(updated.mean()),
                original_brier=float(np.mean((plain-truth)**2)),calibrated_brier=float(np.mean((updated-truth)**2)))
        pred.append(row)
    scores={}
    for d in (".25",".5","1"):
        k=str(float(d));xs=[r["arms"][k] for r in pred]
        stats={f:float(np.mean([x[f] for x in xs])) for f in xs[0]}
        scenes=sorted({r["scene"] for r in pred})
        clusters=np.asarray([[sum(r["arms"][k]["calibrated_brier"]-r["arms"][k]["original_brier"] for r in pred if r["scene"]==scene),
                              sum(r["scene"]==scene for r in pred)] for scene in scenes])
        rng=np.random.default_rng(618008);boot=clusters[rng.integers(0,len(scenes),size=(5000,len(scenes)))].sum(axis=1)
        stats["delta_brier_ci"]=np.percentile(boot[:,0]/boot[:,1],[2.5,97.5]).tolist()
        scores[k]=stats
    err=[r["validation_errors"] for r in sources if r["validation_errors"]]
    a.out.mkdir(parents=True,exist_ok=False);put(a.out/"recoveries.json",sources);put(a.out/"fold_predictions.json",pred)
    put(a.out/"summary.json",dict(n=len(sources),achieved=sum(r["achieved"] for r in sources),near_bin_mass=fits,
       estimated_source_scenes=foldmeta,validated_pixels=sum(r["n"] for r in err),
       source_error_within_10cm=sum(r["under_10cm"] for r in err),forecasts=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("fit","src","out"):p.add_argument("--"+n,type=Path,required=True)
    run(p.parse_args())
