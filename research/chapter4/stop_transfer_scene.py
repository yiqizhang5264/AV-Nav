"""Scene-level paired uncertainty and calibration transfer at the first historical camera."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from stop_transfer_evaluate import wait
from stop_transfer_sources import load,save,sha


def paired(scene_values,seed):
    """Use scene clusters, retaining the original target episode weights."""
    if not scene_values:return None
    stat=np.array([[sum(x),len(x)] for scene,x in sorted(scene_values.items())])
    rng=np.random.default_rng(seed)
    samp=stat[rng.integers(0,len(stat),size=(5000,len(stat)))].sum(axis=1)
    val=stat.sum(axis=0)
    return dict(n=int(val[1]),scenes=len(stat),mean=float(val[0]/val[1]),
                interval=np.percentile(samp[:,0]/samp[:,1],[2.5,97.5]).tolist())


def main(a):
    wait(a.scores/"summary.json");s=load(a.scores/"summary.json")
    path=a.scores/"public_predictions.json";oracle=a.scores/"native_truth.json"
    if sha(path.read_bytes())!=s["public_seal"]["forecasts"] or sha(oracle.read_bytes())!=s["truth_sha"]:
        raise ValueError("Stop transfer inputs do not match the finished run")
    pp=load(path);tt=load(oracle);summary={}
    for cohort in ("natural","empty","nonempty"):
        summary[cohort]={}
        for target in ("location","joint"):
            entries=[]
            for r,t in zip(pp,tt):
                if r["cohort"]!=cohort:continue
                if r["uid"]!=t["uid"] or r["cohort"]!=t["cohort"]:raise ValueError("Incorrect join")
                view=r["views"].get("stay");truth=t["views"].get("stay",{}).get(target)
                if not view or view["binding"]!="bound" or truth is None:continue
                q={m:view["forecast"].get(target+"/"+m) for m in ("depth","score","joint")}
                if None in q.values():continue
                entries.append((r["scene"],r["uid"],truth,q))
            scalars=defaultdict(lambda:defaultdict(list))
            rank=[]
            for scene,uid,y,q in entries:
                scalars["prevalence"][scene].append(y)
                for model,x in q.items():
                    scalars[model+"/estimated"][scene].append(x)
                    scalars[model+"/overforecast"][scene].append(x-y)
                    scalars[model+"/brier"][scene].append((x-y)**2)
                    if model!="score":scalars[model+"_minus_score/brier"][scene].append((x-y)**2-(q["score"]-y)**2)
                if not y:rank.append((q["joint"],uid,scene))
            summary[cohort][target]=dict(estimates={k:paired(v,221216) for k,v in scalars.items()},
                ranked_errors=[dict(probability=x,uid=u,scene=sc) for x,u,sc in sorted(rank,reverse=True)[:3]])
    a.out.mkdir(exist_ok=False,parents=True);save(a.out/"summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scores",type=Path);p.add_argument("out",type=Path);main(p.parse_args())
