"""Paired scene bootstrap for generic physical surface camera ranks and selected gains."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def compute(a):
    rows=[json.loads(l) for l in a.truth.read_bytes().splitlines()]
    forecast=json.loads(a.geometry.read_bytes())
    pred={r["uid"]:r for r in forecast["rows"]}
    rc=json.loads(a.protocol.read_bytes())
    scopes=("all_bound","legal","other")
    scenes=sorted({r["scene"] for r in rc["samples"]})
    geo=forecast["manifest_sha256"]
    if geo!=rc["manifest_sha256"] or not {r["uid"] for r in rows}.issubset(pred):raise ValueError("Inconsistent measurements and frozen scores")
    wc=np.random.default_rng(20261214).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=3000)
    out={}
    for scope in scopes:
        sums={m:np.zeros(len(scenes)) for m in ["rho_diff","selected_actual_delta","selected_minus_forward"]}
        ns={m:np.zeros(len(scenes)) for m in sums}
        for row in rows:
            if scope=="legal" and row["role"]!="legal_goal" or scope=="other" and row["role"]=="legal_goal":continue
            ix=scenes.index(row["scene"])
            r=pred[row["uid"]];branches=row["views"]
            keys=[k for k,b in branches.items() if b["achieved"] and k!="stay"]
            targets=[branches[k]["novel_voxels"][0] for k in keys]
            if max(targets,default=0)>0:
                def gain(k):return branches[k]["novel_voxels"][0]/max(targets) if branches[k]["achieved"] else 0
                constrained=gain(r["choices"]["consistent_novelty"])
                for m,base in [("selected_actual_delta",gain(r["choices"]["naive_novelty"])),("selected_minus_forward",gain("forward"))]:
                    sums[m][ix]+=constrained-base;ns[m][ix]+=1
            if len(set(targets))<2:continue
            est=[[r["scores"][k][m] for k in keys] for m in ("naive_novelty","consistent_novelty")]
            if any(len(set(vals))<2 for vals in est):continue
            corr=[spearmanr(v,targets).statistic for v in est]
            sums["rho_diff"][ix]+=corr[1]-corr[0];ns["rho_diff"][ix]+=1
        group={}
        for m in sums:
            xx=(wc@sums[m]);nn=(wc@ns[m]);x=xx[nn>0]/nn[nn>0]
            group[m]=dict(n=int(ns[m].sum()),mean_delta=float(sums[m].sum()/ns[m].sum()) if ns[m].sum() else None,
                          ci95=np.quantile(x,[.025,.975]).tolist() if len(x) else None,valid_resamples=len(x))
        out[scope]=group
    with a.out.open("x") as f:json.dump(dict(atom="scene bootstrap, 3000 fixed-seed replicates; each statistic is a paired within-start difference, 2cm occupancy",data=out),f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("truth","geometry","protocol","out"):p.add_argument(k,type=Path)
    compute(p.parse_args())
