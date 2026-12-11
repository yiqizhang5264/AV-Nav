"""Audit every nonnegative primitive price without tuning it on captured labels."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import minimum_filter

from range_owner_predict import COLLECTOR,action_support
from range_source_identity import verified
from range_surface_owners import FOLDS
from ray_relay import measured_obstacles,clear_motion,source_plans
from voxel_context_source import digest,put


def sweep(values,seqs):
    """Evaluate open intervals of t=price/(1+price) and all positive utility intersections."""
    rewards=np.asarray(values).T
    costs=np.array(list(map(len,seqs)),float)
    critical={0.,1.}
    for g in rewards:
        for i,a in enumerate(g):
            for j,b in enumerate(g[:i]):
                den=a*(costs[j]-1)-b*(costs[i]-1)
                if den:
                    t=(b-a)/den
                    if 0<t<1:critical.add(float(t))
    cuts=sorted(critical)
    def pick(t):
        divisor=1+t*(costs-1)
        scores=np.divide(rewards,divisor[None,:],out=np.zeros_like(rewards),where=divisor[None,:]!=0)
        if t==1:
            scores[:,costs==0]=np.where(rewards[:,costs==0]>0,np.inf,0.)
        return tuple(min(range(len(seqs)),key=lambda j:(-round(s[j],12),costs[j],seqs[j])) for s in scores)
    intervals=[]
    for lo,hi in zip(cuts,cuts[1:]):
        if hi-lo < 1.e-12:continue
        full=pick((lo+hi)/2)
        if full[0]!=full[1]:
            if intervals and intervals[-1]["t_end"]==lo and intervals[-1]["commands"]==[list(seqs[j]) for j in full]:
                intervals[-1]["t_end"]=hi
            else:
                intervals.append(dict(t_begin=lo,t_end=hi,commands=[list(seqs[j]) for j in full]))
    prices={}
    for price in (0.,.25,.5,1.,2.,4.):
        p=pick(price/(1+price))
        prices[str(price)]=[list(seqs[j]) for j in p]
    return dict(intervals=intervals,prices=prices,
                length_t=sum(v["t_end"]-v["t_begin"] for v in intervals))


def run(a):
    until=a.pred/"seal.json"
    while not until.is_file():
        if not a.wait:raise ValueError("Unsealed source choices")
        time.sleep(15)
    s=json.loads(until.read_text());verified(a.pred/"rows.json",s.get("forecast_sha",s.get("predictions")))
    verified(a.collector,COLLECTOR)
    lib=importlib.util.spec_from_file_location("fixed_camera",a.collector)
    source=importlib.util.module_from_spec(lib);lib.loader.exec_module(source);source.np=np
    results=[]
    for r in json.loads((a.pred/"rows.json").read_text()):
        if r.get("n_saturated",0)==0:continue
        uid=r["uid"];fold=r.get("fold","prospective180")
        if a.new:p=a.new/"source"/uid/"source.npz"
        else:p=a.runs/("ch4_source_views_20261211_"+FOLDS[fold][0])/f"{r['scene']}_{r['row_index']}"/"stay.npz"
        with np.load(p) as z:
            mask=z["predicted_mask"]
            norm=z["depth_norm"] if a.new else (np.clip(z["depth"],.5,5.)-.5)/4.5
        inner=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
        y,x=np.nonzero(inner);index=np.linspace(0,len(x)-1,min(1024,len(x)),dtype=int);x,y=x[index],y[index]
        p=a.pred/(uid+".npz");verified(p,r["ray_sha"])
        with np.load(p) as v:
            coords=v["yx"]
            table=np.ones(mask.shape)
            table[tuple(coords.T)]=v["weights"][-1]
        sat=norm[y,x]==1;weights=table[y,x]
        if sat.any():weights[sat]/=weights[sat].mean()
        w=np.stack([np.ones(len(x)),weights])
        obs=measured_obstacles(norm)
        metric=np.where((norm>0)&(norm<1),.5+4.5*norm,np.nan)
        rr=dict(uid=uid,fold=fold,scene=r["scene"],pools={})
        for pool,plans in (("relay",source_plans(mask)),("camera14",source.view_plans(metric,mask,True))):
            cmds=sorted({tuple(c) for c in plans.values() if clear_motion(obs,c)})
            vals=[]
            for cmd in cmds:
                projected=action_support(norm,y,x,cmd)*(1+len(cmd))
                vals.append((w@projected)/w.sum(axis=1))
            result=sweep(vals,cmds)
            old=[r["choices"][pool][m]["commands"] for m in ("flat","center_rgb_range")]
            if result["prices"]["1.0"]!=old:
                # Original tie-break used sorted action names, map invariant ties
                # at unit price to the published commands; open intervals use one
                # common canonical physical command ordering for both methods.
                original_diff=(old[0]!=old[1])
                if original_diff!=(result["prices"]["1.0"][0]!=result["prices"]["1.0"][1]):
                    raise ValueError("Changed published comparison at price one")
                result["unit_price_tie_alias"]=old
            rr["pools"][pool]=result
        results.append(rr)
    summary={}
    for fold in sorted({r["fold"] for r in results}):
        subset=[r for r in results if r["fold"]==fold]
        summary[fold]={}
        for pool in ("relay","camera14"):
            units=[r["pools"][pool] for r in subset]
            summary[fold][pool]=dict(n=len(units),any_open_price=sum(bool(x["intervals"]) for x in units),
                price_differences={p:sum(x["prices"][p][0]!=x["prices"][p][1] for x in units) for p in units[0]["prices"]},
                width_t_median_among_changers=float(np.median([x["length_t"] for x in units if x["intervals"]])) if any(x["intervals"] for x in units) else None)
    a.out.mkdir(parents=True,exist_ok=False)
    put(a.out/"rows.json",results);put(a.out/"summary.json",dict(source_seal=digest(until.read_bytes()),groups=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("pred","runs","new","collector","out"):p.add_argument("--"+n,type=Path,required=n in ("pred","collector","out"))
    p.add_argument("--wait",action="store_true")
    run(p.parse_args())
