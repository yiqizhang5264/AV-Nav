"""Require the scene's positive calibration pose to come from a different source prefix."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);args=p.parse_args()
    root=args.out
    refs={(r["fold"],r["scene"]):r["control"] for r in json.loads((root/"scene_controls.json").read_bytes())}
    entries=[json.loads(line) for f in sorted(root.glob("*.jsonl")) for line in f.read_bytes().splitlines()]
    stats={}
    for fold in sorted({r["fold"] for r in entries}):
        ff=[r for r in entries if r["fold"]==fold]
        classified=[]
        for r in ff:
            c=refs[fold,r["scene"]]
            independent=bool(c and c["geometry_and_pixel_counts_match"] and c["row_sha256"]!=r["row_sha256"])
            r["independent_control"]=independent
            if r["review_truth"]=="no_legal_overlap" and r["verdict"]=="yes":
                classified.append(r)
        valid=[r for r in classified if r["geometry_and_pixel_counts_match"] and r["independent_control"]]
        support=[r for r in valid if r["majority_excluded_goal"]]
        stats[fold]=dict(denominator=len(classified),independently_calibratable=len(valid),strong_lower_bound=len(support),
            independent_sources=len({r["row_sha256"] for r in support}),
            strong_by_accepted_label=Counter(r["category"] for r in support),
            accepted_two_route_denominator=sum(r["is_two_route_new_accept"] for r in classified),
            accepted_two_route_support=sum(r["is_two_route_new_accept"] for r in support))
    with (root/"different_prefix_calibration.json").open("x") as f:json.dump(stats,f,indent=2)
    print(stats)


if __name__=="__main__":main()
