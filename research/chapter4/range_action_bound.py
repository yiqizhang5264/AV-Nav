"""Bound every alternative command's advantage under arbitrary mass-preserving saturated ray weights."""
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


def attainable(delta, saturated):
    """All weights nonnegative, sum over saturated rays fixed to their count."""
    if not len(delta):return 0.
    if not saturated.any():return float(delta.mean())
    return float((delta[~saturated].sum()+saturated.sum()*delta[saturated].max())/len(delta))


def experiment(norm,mask,source,previous):
    inner=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
    ys,xs=np.nonzero(inner)
    index=np.linspace(0,len(xs)-1,min(1024,len(xs)),dtype=int)
    y,x=ys[index],xs[index]
    saturated=norm[y,x]==1
    obstacles=measured_obstacles(norm)
    metric=np.where((norm>0)&(norm<1),.5+4.5*norm,np.nan)
    both={"relay":source_plans(mask),"camera14":source.view_plans(metric,mask,True)}
    values={}
    result={}
    for pool,plans in both.items():
        selected=previous[pool]["flat"]
        winner=tuple(selected["commands"])
        for seq in plans.values():
            command=tuple(seq)
            if command not in values and clear_motion(obstacles,seq):
                values[command]=action_support(norm,y,x,seq)
        if winner not in values:raise ValueError("Previous winner is now infeasible")
        v=values[winner]
        base=float(v.mean()) if len(v) else 0.
        if not np.isclose(base,selected["value"],rtol=0.,atol=1.e-12):
            raise ValueError("Original flat utility not reproduced")
        contenders={}
        for name,seq in plans.items():
            command=tuple(seq)
            if command==winner or command not in values:continue
            delta=values[command]-v
            u=attainable(delta,saturated)
            if not saturated.any() and u>1e-12:raise ValueError("Non-saturated source changes winner")
            alternative=float(delta.mean()) if len(delta) else 0.
            contenders[command]=dict(name=name,commands=seq,best_possible_advantage=u,flat_advantage=alternative)
        leading=max(contenders.values(),key=lambda q:q["best_possible_advantage"],default=None)
        result[pool]=dict(selected=list(winner),cutoff=1.e-12,n_rays=len(x),n_sat=int(saturated.sum()),
              could_strictly_win=bool(leading and leading["best_possible_advantage"]>1.e-12),
              attainable_tie=bool(leading and abs(leading["best_possible_advantage"])<=1.e-12),
              witness=leading,alternatives=list(contenders.values()))
    return result


def main(a):
    while not (a.pred/"seal.json").is_file():
        if not a.wait:raise ValueError("Original frozen actions not available")
        time.sleep(20)
    verified(a.collector,COLLECTOR)
    lib=importlib.util.spec_from_file_location("source_plans_14",a.collector)
    source=importlib.util.module_from_spec(lib);lib.loader.exec_module(source);source.np=np
    seal=json.loads((a.pred/"seal.json").read_text())
    verified(a.pred/"rows.json",seal["predictions" if a.new else "forecast_sha"])
    rows=json.loads((a.pred/"rows.json").read_text())
    observations=[]
    for q in rows:
        fold=q.get("fold","prospective180")
        out=dict(uid=q["uid"],scene=q["scene"],status=q["status"],fold=fold)
        observations.append(out)
        if q["status"]!="weak":continue
        if a.new:
            p=a.new/"source"/q["uid"]/"source.npz"
        else:
            foldpath=a.runs/("ch4_source_views_20261211_"+FOLDS[fold][0])
            p=foldpath/f"{q['scene']}_{q['row_index']}"/"stay.npz"
        with np.load(p) as z:
            mask=z["predicted_mask"]
            norm=z["depth_norm"] if a.new else (np.clip(z["depth"],.5,5.)-.5)/4.5
        out["exposed"]=q["n_saturated"]>0
        out["bounds"]=experiment(norm,mask,source,q["choices"])
    stats={}
    for fold in sorted({r["fold"] for r in observations}):
        subset=[r for r in observations if r["fold"]==fold]
        weak=[r for r in subset if r["status"]=="weak"]
        s=dict(n=len(subset),weak=len(weak),exposed=sum(r["exposed"] for r in weak))
        for p in ("relay","camera14"):
            counter=Counter()
            for r in weak:
                if not r["exposed"]:continue
                v=r["bounds"][p]
                if v["witness"] is None:
                    counter["single_eligible_command"]+=1
                elif v["could_strictly_win"]:
                    counter["strict_change_possible"]+=1
                elif v["attainable_tie"]:
                    counter["at_most_tie"]+=1
                else:
                    counter["strictly_dominated"]+=1
            s[p]=counter
        stats[fold]=s
    a.out.mkdir(exist_ok=False,parents=True)
    put(a.out/"rows.json",observations)
    put(a.out/"summary.json",dict(groups=stats,input_seal=digest((a.pred/"seal.json").read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("pred","out","collector","runs","new"):p.add_argument("--"+n,type=Path,required=n in ("pred","out","collector"))
    p.add_argument("--wait",action="store_true")
    main(p.parse_args())
