"""Unblind only the held-out raw ranges at the already sealed source pixels."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from ray_relay_observable import score
from voxel_context_source import digest,put


def main(a):
    while not all(p.is_file() for p in (a.nav/"summary.json",a.nav/"rows.json",a.seal/"seal.json")):
        if not a.wait:raise ValueError("Require sealed forecast and completed prospective panel")
        time.sleep(20)
    s=json.loads((a.seal/"seal.json").read_text());assert digest((a.seal/"index.json").read_bytes())==s["index_sha"]
    src_truth={r["uid"]:r for r in json.loads((a.nav/"rows.json").read_text())}
    rows=[]
    for r in json.loads((a.seal/"index.json").read_text()):
        if not r["n"]:continue
        uid=r["uid"];q=src_truth[uid];p=a.seal/(uid+".npz");assert digest(p.read_bytes())==r["prediction_sha"]
        v=np.load(p);xx=v["xx"];yy=v["yy"];ep=a.endpoints/(q["scene"]+"_"+str(q["row_index"]))
        d=np.load(ep/"stay.npz")["depth"][yy,xx]
        if not np.all(d>=5):raise ValueError("Observed source was not upper-saturated")
        valid=np.isfinite(d)&(d>5);x=dict(uid=uid,scene=q["scene"],group=q["source_group"],
            strict_pixels=int(valid.sum()),at_or_infinite=int((~valid).sum()),forecasts={})
        if not valid.any():continue
        yy,xx,d=yy[valid,None],xx[valid,None],d[valid,None]
        for step in (.25,.5,1.):
            k=str(step);actual=score(xx,yy,d,step)[:,0]
            item=dict(actual=float(actual.mean()))
            for model in ["point","censored","calibrated"]:
                f=v[k+"_"+model][valid];item[model]=float(f.mean());item[model+"_brier"]=float(np.mean((f-actual)**2))
            x["forecasts"][k]=item
        rows.append(x)
    summary=group_metrics(rows)
    a.out.mkdir(exist_ok=False,parents=True);put(a.out/"rows.json",rows)
    put(a.out/"summary.json",dict(n=s["n"],weak=s["weak"],exposed=s["exposed"],groups=summary,
        primary_actions_unchanged=s["main_action_sha"],input_forecasts=s["index_sha"]))


def group_metrics(rows):
    summary={}
    for group in ("all","legal","partial","zero"):
        records=[r for r in rows if group=="all" or r["group"]==group]
        group_results={}
        for step in ("0.25","0.5","1.0"):
            detail=[r["forecasts"][step] for r in records]
            vals=({k:float(np.mean([d[k] for d in detail])) for k in detail[0]} if detail else {})
            if detail:
                names=sorted({r["scene"] for r in records})
                a0=np.array([[sum(r["forecasts"][step]["calibrated_brier"]-r["forecasts"][step]["censored_brier"] for r in records if r["scene"]==name),sum(r["scene"]==name for r in records)] for name in names])
                rng=np.random.default_rng(618008);draw=a0[rng.integers(0,len(names),size=(5000,len(names)))].sum(axis=1)
                vals["calibrated_minus_uncalibrated_ci"]=np.percentile(draw[:,0]/draw[:,1],[2.5,97.5]).tolist()
            group_results[step]=vals
        summary[group]=dict(n=len(records),by_step=group_results)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("nav","seal","endpoints","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--wait",action="store_true");main(p.parse_args())
