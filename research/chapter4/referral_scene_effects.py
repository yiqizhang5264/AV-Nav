"""Scene-cluster summaries of paired endpoint referrals; zero triggers stay in denominator."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


METHODS=("strict","two_route","any_high")
METRICS=("new_same_legal_weak_source","already_strong_same_legal","all_legal_referrals",
         "zero_overlap_referrals","indeterminate_referrals","all_referrals")


def adjudicate(row,method):
    v=row["methods"][method]
    if v["endpoint_index"] is None:return []
    out=["all_referrals"]
    t=v["endpoint_truth"]
    if t=="true":
        out.append("all_legal_referrals")
        if v["binding"]=="same_legal":
            out.append("new_same_legal_weak_source" if row["source_confidence"]<.8 else
                       "already_strong_same_legal")
    elif t=="no_legal_overlap":
        out.append("zero_overlap_referrals")
    else:
        out.append("indeterminate_referrals")
    return out


def report(rows,samples):
    if not samples:return {"n_episodes":0}
    scenes=sorted({s["scene"] for s in samples})
    matrix=np.zeros((len(scenes),len(METHODS),len(METRICS)),dtype=np.int64)
    denominator=np.zeros(len(scenes),dtype=np.int64)
    groups=defaultdict(list)
    for r in rows:groups[r["row_sha256"]].append(r)
    branch_totals={method:Counter() for method in METHODS}
    for item in samples:
        j=scenes.index(item["scene"])
        denominator[j]+=1
        for m,method in enumerate(METHODS):
            positives=set()
            for r in groups.get(item["row_sha256"],[]):
                labels=adjudicate(r,method)
                positives.update(labels)
                branch_totals[method].update(labels)
            for label in positives:matrix[j,m,METRICS.index(label)]+=1
    # Resample whole scenes while retaining original episode counts within each.
    # One statistic is the share of episodes with at least one branch of a
    # given type. This is an opportunity measure, not an online policy rate.
    rng=np.random.default_rng(6201211)
    idx=rng.integers(0,len(scenes),(4000,len(scenes)))
    total=matrix.sum(axis=0)
    boot=100*matrix[idx].sum(axis=1)/denominator[idx].sum(axis=1)[:,None,None]
    comparisons={}
    for m,n in ((1,0),(1,2)):
        items={}
        for k,metric in enumerate(METRICS):
            diff=boot[:,m,k]-boot[:,n,k]
            items[metric]=dict(unique_episode_difference=int(total[m,k]-total[n,k]),
                        difference_percentage_points=float(100*(total[m,k]-total[n,k])/len(samples)),
                        scene_bootstrap_percentile_95=np.percentile(diff,[2.5,97.5]).tolist())
        comparisons[METHODS[m]+" minus "+METHODS[n]]=items
    return dict(n_episodes=len(samples),n_scenes=len(scenes),n_triggered=len(groups),
            n_branch_records=len(rows),unique_episodes={m:dict(zip(METRICS,map(int,total[i])))
                                                        for i,m in enumerate(METHODS)},
            branch_totals=branch_totals,comparisons=comparisons)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source_protocol",type=Path)
    ap.add_argument("analysis_directory",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--previous-samples",type=Path,nargs="*",default=[])
    args=ap.parse_args()
    data=json.loads(args.source_protocol.read_bytes())["samples"]
    previous=[r for p in args.previous_samples for r in json.loads(p.read_bytes())["samples"]]
    known={r["row_sha256"] for r in previous}
    scene_set={r["scene"] for r in previous}
    path=args.analysis_directory/"pairs.jsonl"
    rows=[json.loads(b) for b in path.read_bytes().splitlines()]
    def subset(selected):
        keys={r["row_sha256"] for r in selected}
        return report([r for r in rows if r["row_sha256"] in keys],selected)
    result=dict(protocol_hash=sha256(args.source_protocol.read_bytes()).hexdigest(),
                pairs_hash=sha256(path.read_bytes()).hexdigest(),
                outputs="At least one returned branch in a fixed finite option pool; no online viewpoint selection.",
                all=subset(data),new_prefix=subset([r for r in data if r["row_sha256"] not in known]),
                new_scene=subset([r for r in data if r["scene"] not in scene_set]))
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2);f.write("\n")


if __name__=="__main__":
    main()
