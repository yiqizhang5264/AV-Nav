"""Assess one actual source-vs-later rotation per historical occurrence at identical body XYZ."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from stop_transfer_evaluate import wait
from stop_transfer_scene import paired
from stop_transfer_sources import load,save,sha


def main(a):
    wait(a.scores/"summary.json");s=load(a.scores/"summary.json")
    pp=a.scores/"public_predictions.json";tt=a.scores/"native_truth.json"
    if sha(pp.read_bytes())!=s["public_seal"]["forecasts"] or sha(tt.read_bytes())!=s["truth_sha"]:raise ValueError("Unsealed evidence")
    pairs=[]
    for p,t in zip(load(pp),load(tt)):
        if (p["uid"],p["cohort"])!=(t["uid"],t["cohort"]):raise ValueError("Wrong historical source")
        stay=p["views"].get("stay")
        if not stay or stay["binding"]!="bound" or "stay" not in t["views"]:continue
        options=defaultdict(list)
        for name,x in p["views"].items():
            if name=="stay" or x["binding"]!="bound" or name not in t["views"] or not x["commands"]:continue
            if np.linalg.norm(np.array(x["xyz"])-stay["xyz"])>.001:continue
            group="repeat" if stay["rgb"]==x["rgb"] else "different"
            options[group].append((len(x["commands"]),name))
        for group,candidates in sorted(options.items()):
            _,k=min(candidates);x=p["views"][k];ts=t["views"]["stay"];tx=t["views"][k]
            info=dict(cohort=p["cohort"],uid=p["uid"],scene=p["scene"],arm=k,group=group,eligible_views=len(candidates),
                      source_truth=ts["location"],endpoint_truth=tx["location"],source_joint=ts["joint"],endpoint_joint=tx["joint"],
                      unchanged_distance=abs(ts["dist"]-tx["dist"]),models={})
            for key in stay["forecast"]:
                a0=stay["forecast"][key];a1=x["forecast"][key]
                info["models"][key]=dict(source=a0,endpoint=a1,
                    difference=None if a0 is None or a1 is None else a1-a0,
                    decisions={str(th):[a0 is not None and a0>=th,a1 is not None and a1>=th] for th in [.8,.95]})
            pairs.append(info)
    out={}
    for lab in ("natural","empty","nonempty"):
        for g in ("repeat","different"):
            rr=[q for q in pairs if q["cohort"]==lab and q["group"]==g]
            summary=dict(n=len(rr),location_truth_changes=sum(q["source_truth"]!=q["endpoint_truth"] for q in rr),
                largest_distance_discrepancy=max((q["unchanged_distance"] for q in rr),default=None),models={})
            out[lab+"/"+g]=summary
            for key in (rr[0]["models"] if rr else {}):
                shifts=defaultdict(list);counts=Counter()
                for q in rr:
                    measured=q["models"][key];diff=measured["difference"]
                    if diff is not None:shifts[q["scene"]].append(abs(diff));counts["both_scored"]+=1
                    for th,(v0,v1) in measured["decisions"].items():
                        counts[th+"/enter"]+=not v0 and v1;counts[th+"/leave"]+=v0 and not v1
                summary["models"][key]=dict(changes=counts,absolute_probability_change=paired(shifts,12921))
    a.out.mkdir(exist_ok=False,parents=True);save(a.out/"pairs.json",pairs);save(a.out/"summary.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("scores",type=Path);p.add_argument("out",type=Path);main(p.parse_args())
