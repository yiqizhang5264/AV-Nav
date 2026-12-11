"""Measure how often repeated weak target-class proposals agree on one real physical entity, including wrong entities."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np


def inspect(row):
    per=defaultdict(dict)
    cat=row["category"];info=row.get("goal_map",{"legal":[],"complete":False})
    for t in row["explore"]:
        obs=row.get("observations",{}).get(str(t),{})
        for box in obs.get("detections",[]):
            if not box["source_instances"] or not box["mask_pixels"]:continue
            obj=box["source_instances"][0];sid=obj["id"]
            if not obj["raw"] or obj["raw"].strip().lower() in {"unknown","background","unlabeled"}:continue
            if obj["count"]*2<=box["mask_pixels"]:continue
            measure=next((z for z in box["legal"] if z["instance"]==sid),None)
            role="registered_goal" if sid in info["legal"] else ("other_known_entity" if info["complete"] else "incomplete_mapping")
            item=dict(t=t,score=box["confidence"],sid=sid,raw=obj["raw"],role=role,semantic_purity=obj["count"]/box["mask_pixels"],
                      gt_iou=measure["mask_iou"] if measure else None,rgb=obs["rgb_sha"],position=obs["camera"]["xyz"])
            if t not in per[sid] or per[sid][t]["score"]<item["score"]:per[sid][t]=item
    records=[]
    for sid,measurements in per.items():
        ordered=[measurements[t] for t in sorted(measurements)]
        high=next((it["t"] for it in ordered if it["score"]>=.8),None)
        first={}
        for current in ordered:
            if current["score"]>=.8:continue
            for previous in ordered:
                age=current["t"]-previous["t"]
                if not 1<=age<=6 or previous["score"]>=.8:continue
                delta=float(np.linalg.norm(np.subtract(current["position"],previous["position"])))
                for name,valid in (("two_exposures",True),("different_rgb",previous["rgb"]!=current["rgb"]),
                                   ("translated",previous["rgb"]!=current["rgb"] and delta>=.23)):
                    if valid and name not in first:
                        first[name]=dict(before=previous["t"],after=current["t"],center_distance_m=delta,
                            confidence=[previous["score"],current["score"]],same_rgb=previous["rgb"]==current["rgb"],
                            any_strict_match=any((z["gt_iou"] or 0)>=.5 for z in (previous,current)),
                            first_high_ever_before_or_at=high is not None and high<=current["t"],
                            first_high_after=(high-current["t"] if high is not None and high>current["t"] else None))
        records.append(dict(sid=sid,raw=ordered[0]["raw"],role=ordered[0]["role"],first_ordinary_high=high,repeat=first,
                            n_exposures=len(ordered),n_distinct_rgb=len({z["rgb"] for z in ordered})))
    return dict(uid=row["uid"],category=cat,physical_entities=records)


def aggregate(rows):
    out={k:Counter() for k in ("one_high","two_exposures","different_rgb","translated",
                               "two_exposures_new","different_rgb_new","translated_new")}
    for record in rows:
        per=defaultdict(set)
        for e in record["physical_entities"]:
            role=e["role"]
            def add(key):
                out[key][role+"_entities"]+=1;per[key].add(role)
            if e["first_ordinary_high"] is not None:add("one_high")
            for k,b in e["repeat"].items():
                add(k)
                if not b["first_high_ever_before_or_at"]:
                    add(k+"_new")
                    if b["first_high_after"] is not None:out[k+"_new"][role+"_later_high_entities"]+=1
                    if b["any_strict_match"]:out[k+"_new"][role+"_tight_match_entities"]+=1
        for policy,roles in per.items():
            for role in roles:out[policy][role+"_episodes"]+=1
    return out


def main(a):
    if not (a.run/"complete.json").exists():raise ValueError("Historical cohort incomplete")
    uids=json.loads((a.run/"protocol.json").read_bytes())["uids"]
    rows=[inspect(json.loads((a.run/uid.replace(":","_")/"trajectory.json").read_bytes())) for uid in uids]
    with a.output.open("x") as f:json.dump(dict(rows=rows,all20=aggregate(rows),
        independent19=aggregate([r for r in rows if r["uid"]!="TEEsavR23oF:0"]),
        rule="All ordinary target proposals. Unambiguous raw instance >50% of SAM. Pair two sub-0.80 proposals within six recorded actions; measure exact same image, then require distinct RGB, then require camera translation >=0.23m. Exact same physical ID is privileged diagnostic. Compare with any ordinary high for same entity, including later occurrence. No simulated state/recovery. Incomplete goal lists cannot produce classified false instances."),f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);p.add_argument("output",type=Path);main(p.parse_args())
