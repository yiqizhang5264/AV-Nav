"""Episode-level first evidence and cluster-resampled marginal recurrence on the sealed native sample."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def read(p):return json.loads(p.read_bytes())


def ci(rows,seed):
    values=np.asarray(rows,dtype=int)
    g=np.random.default_rng(seed)
    draws=values[g.integers(0,len(values),size=(3000,len(values)))].sum(axis=1)
    usable=draws[:,1]>0
    rates=draws[usable,0]/draws[usable,1]
    point=values.sum(axis=0)
    return dict(numerator=int(point[0]),denominator=int(point[1]),conditional_fraction=point[0]/point[1] if point[1] else None,
                valid_resamples=int(usable.sum()),ci95=np.quantile(rates,[.025,.975]).tolist() if len(rates) else None)


def first_signals(row,seq):
    events=row["src"];episode={}
    for k,fun in [("first_any",lambda s:True),("first_high",lambda s:s["strong"]),
                  ("first_weak_true",lambda s:s["sid"] is not None and not s["strong"]),
                  ("first_strong_true",lambda s:s["sid"] is not None and s["strong"]),
                  ("first_high_unbound",lambda s:s["sid"] is None and s["strong"])]:
        src=next((s for s in events if fun(s)),None)
        if src is None:episode[k]=None;continue
        t=src["t"]
        def earliest(predicate):
            return next((u for u in range(t,len(seq)) if predicate(seq[u])),None)
        n=earliest(lambda mc:mc[0]=="navigate");stop=earliest(lambda mc:mc[1]==0)
        episode[k]=dict(t=t,score=src["conf"],sid=src["sid"],label=src["role"],
                        first_following_navigate=n,actions_until_navigate=n-t if n is not None else None,
                        earlier_navigate=any(m=="navigate" for m,c in seq[:t]),first_following_stop=stop,
                        actions_until_stop=stop-t if stop is not None else None,tail_actions=len(seq)-t)
    return episode


def evaluate(rows):
    result={}
    for strong in ["weak","strong"]:
        leg=strong=="strong"
        for h in [1,3,6]:
            counts=[]
            for row in rows:
                seen=set();total=0;success=0
                for ev in row["src"]:
                    if ev["sid"] is None or ev["strong"]!=leg or ev["sid"] in seen:continue
                    seen.add(ev["sid"])
                    window=ev["windows"][str(h)]
                    if window["full_window"]:
                        success+=int(window["strong"]);total+=1
                counts.append((success,total))
            result[f"{strong}_first_per_instance_h{h}"]=ci(counts,20261212)
    return result


def main(a):
    stats=read(a.summary)
    rows=stats["rows"];first={};groups={}
    for x in rows:
        seq=read(a.run/x["uid"].replace(":","_")/"trajectory.json")["actions"]
        first[x["uid"]]=first_signals(x,seq)
    for tag,subset in [("all20",rows),("independent19",[z for z in rows if z["uid"]!="TEEsavR23oF:0"])]:
        groups[tag]=evaluate(subset)
    with a.output.open("x") as f:
        json.dump(dict(all_first_signals=first,scene_bootstrap_3000=groups,
            rule="One initial source per episode, instance and source strength; full original horizon and all photos bound. Resample physical scenes with replacement; no extrapolation to unregistered scenes. Navigation/STOP times are original observed responses only."),f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","summary","output"):p.add_argument(k,type=Path)
    main(p.parse_args())
