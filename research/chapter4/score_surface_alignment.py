"""Compare frozen shape-forecast rankings to independent native target surface endpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr


def vals(branch, inst):
    legal=branch["real_legal_instances"]
    observed=legal.values() if inst is None else [legal[str(inst)]] if str(inst) in legal else []
    return sum(v["new_voxels"][0] for v in observed)


def main(a):
    pred=json.loads(a.predictions.read_bytes());meta=json.loads((a.truth/"complete.json").read_bytes())
    if pred["manifest_sha256"]!=meta["manifest"]:
        raise ValueError("Manifest mismatch")
    rows={r["uid"]:r for r in map(json.loads,(a.truth/"rows.jsonl").read_bytes().splitlines())}
    if set(rows)!={p["uid"] for p in pred["rows"]}:
        raise ValueError("Unmatched view cohorts")
    by={}
    paired={}
    for p in pred["rows"]:
        t=rows[p["uid"]]
        if p["triggered"]!=t["acquired"]:
            raise ValueError("Frozen trigger differs")
        if not p["triggered"]:
            continue
        branches=t["branches"]
        if (set(p["commands"])!=set(branches) or p["source_rgb"]!=branches["stay"]["verified_rgb_sha256"]):
            raise ValueError("Wrong action or source RGB binding")
        for scope in ("all_legal","source_instance"):
            inst=t["source_instance"] if scope=="source_instance" else None
            if scope=="source_instance" and inst is None:
                continue
            scored=[k for k in branches if k!="stay" and branches[k]["planned_pose_reached"]]
            target=[vals(branches[k],inst) for k in scored]
            within={}
            for m,chosen in p["choices"].items():
                v=by.setdefault(scope,{}).setdefault(m,dict(rho=[],selected_gain=[],max_gain=[],selected_failed=0,constant_targets=0,constant_scores=0))
                forecast=[p["scores"][k][m] for k in scored]
                v["constant_targets"]+=len(set(target))<2;v["constant_scores"]+=len(set(forecast))<2
                if len(set(forecast))>1 and len(set(target))>1:
                    within[m]=float(spearmanr(forecast,target).statistic)
                    v["rho"].append(within[m])
                reached=branches[chosen]["planned_pose_reached"]
                v["selected_failed"]+=not reached
                v["selected_gain"].append(vals(branches[chosen],inst) if reached else 0)
                v["max_gain"].append(max([0,*target]))
            for suffix in ("","_per_cost"):
                pair=("naive_novelty"+suffix,"consistent_novelty"+suffix)
                points=paired.setdefault(scope,{}).setdefault(" vs ".join(pair),[])
                if all(k in within for k in pair):
                    points.append([within[k] for k in pair])
    for group in by.values():
        for v in group.values():
            rr=v.pop("rho"); v["rho_nonconstant_prefixes"]=len(rr)
            v["mean_within_prefix_spearman"]=float(np.mean(rr)) if rr else None
            g=v.pop("selected_gain");mx=v.pop("max_gain")
            v["prefixes"]=len(g)
            v["mean_selected_new_cells"]=float(np.mean(g))
            v["mean_pool_oracle_cells"]=float(np.mean(mx))
    common={s:{k:dict(paired_prefixes=len(v),mean_rho_naive_and_constrained=np.mean(v,axis=0).tolist() if v else None)
               for k,v in values.items()} for s,values in paired.items()}
    with a.out.open("x") as handle:json.dump(dict(results=by,common_prefix_comparisons=common,manifest=meta["manifest"],episodes=len(rows),
        rank_metric="Mean within-prefix Spearman among planned and achieved non-stay views with both score and new 2cm legal-instance surface cell counts nonconstant. In policy selections an unreached planned pose receives zero geometric utility. Unit is the episode-prefix. Cases with no source instance identity are retained in all-legal evaluation.",predictions_sha256=hashlib.sha256(a.predictions.read_bytes()).hexdigest()),handle,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions",type=Path);p.add_argument("truth",type=Path);p.add_argument("out",type=Path)
    main(p.parse_args())
