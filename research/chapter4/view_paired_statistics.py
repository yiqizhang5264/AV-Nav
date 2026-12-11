"""Scene-clustered descriptive uncertainty for the frozen high-confidence observation endpoint."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from summarize_source_views import identified, successful


def interval(scene_sums, seed):
    # Columns are numerator, denominator on the same set of source states.
    arr=np.asarray(list(scene_sums.values()),dtype=float)
    num,den=arr.sum(axis=0)
    estimate=num/den if den else None
    res=dict(numerator=int(num),denominator=int(den),estimate=estimate,scene_clusters=len(arr),interval=None)
    if not den or len(arr)<3:
        return res
    rng=np.random.default_rng(seed)
    totals=arr[rng.integers(len(arr),size=(3000,len(arr)))].sum(axis=1)
    nonempty=totals[:,1]>0
    samples=totals[nonempty,0]/totals[nonempty,1]
    bounds=np.quantile(samples,[.025,.975])
    res["finite_draws"]=int(nonempty.sum())
    res["interval"]=bounds.tolist()
    res["degenerate_bootstrap"]=bool(bounds[0]==bounds[1])
    return res


def main(a):
    rows=[json.loads(s) for s in (a.run/"outcomes.jsonl").read_bytes().splitlines()]
    original=json.loads((a.run/"protocol.json").read_bytes())
    scores=json.loads(a.predictions.read_bytes())
    if len(rows)!=len(original["samples"]) or scores["manifest_sha256"]!=original["manifest_sha256"]:
        raise ValueError("Incomplete or mismatched comparison")
    preds={r["uid"]:r for r in scores["rows"]}
    groups=defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
    for r in rows:
        scene=r["scene"]; trigger=r["acquired"]; pred=preds[r["row_sha256"]]
        if trigger!=pred["triggered"]:
            raise ValueError("Trigger mismatch")
        if trigger:
            br=r["branches"];src=identified(br["stay"]); hit=successful(br["stay"])
            best=any(successful(v) for v in br.values())
            new=bool(best and not hit)
        else:
            src=None;new=False
        counts=dict(cue_rate=(trigger,1),legal_initial_mask_given_trigger=(src is not None,trigger),
                    oracle_extra_given_cue=(new,trigger),oracle_extra_overall=(new,1))
        for tag in ("naive_novelty","consistent_novelty","naive_novelty_per_cost","consistent_novelty_per_cost"):
            gain=loss=diff=0
            if trigger:
                choice=pred["choices"][tag]; alt=successful(br[choice])
                gain=int(alt and not hit);loss=int(hit and not alt);diff=int(alt)-int(successful(br["forward"]))
            counts[tag+"_new_vs_stay_per_episode"]=(gain,1)
            counts[tag+"_lost_vs_stay_per_episode"]=(loss,1)
            counts[tag+"_net_vs_stay_per_episode"]=(gain-loss,1)
            counts[tag+"_net_vs_forward_per_episode"]=(diff,1)
        for k,nd in counts.items():
            groups[k][scene]+=nd
    data=dict(episodes=len(rows),fold=scores["fold"],seed=20261211,n_bootstrap=3000,
              unit="Each resampled cluster is one scene with all its episodes. Ratios divide by the stated observed subset; differences count both gain and loss. A degenerate percentile interval measures no between-scene variation in the observed sample and is not a population upper bound. These are view-detection endpoints, not SR or SPL.",
              rows={k:interval(sums,20261211) for k,sums in groups.items()},
              inputs=dict(predictions=hashlib.sha256(a.predictions.read_bytes()).hexdigest(),
                          outcomes=hashlib.sha256((a.run/"outcomes.jsonl").read_bytes()).hexdigest()))
    with a.out.open("x") as f:json.dump(data,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("predictions",type=Path);p.add_argument("out",type=Path)
    main(p.parse_args())
