"""Reconstruct HM3D semantic identity for every archived top-mask review, grouped by scene."""
import argparse
from collections import Counter,defaultdict
import gc
import gzip
import json
from pathlib import Path

import numpy as np
from semantic_mesh_audit import SemanticScene


RULES=dict(coverage_min=.99,depth_fraction_5cm_min=.99,median_depth_error_max_m=.01,
           semantic_absolute_pixel_tolerance=5,semantic_relative_pixel_tolerance=.02,
           class_dominance_strictly_greater=.50,match="exact native goal or exact deployed alias after case, underscore, whitespace normalization",
           cases="all eligible archived top-mask reviews regardless of Qwen verdict, detection threshold or label; one maximal eligible-positive pose per scene when available")


def rows(path):return list(map(json.loads,path.read_bytes().splitlines()))
def normalize(s):return " ".join(s.lower().replace("_"," ").split())


def evaluate(src,sm,case,arm,episode,mesh,aliases):
    end=case["branches"][arm];yaw=-30*case["prefix"][-1]["right_turns"]+sum(30*((a==2)-(a==3)) for a in end["commands"])
    depth,ids=mesh.render(end["body_world"],episode["start_rotation"],yaw)
    folder=src/(case["scene"]+"_"+str(case["row_index"]))
    with np.load(folder/(arm+".npz")) as f:ref=f["depth"];mask=f["predicted_mask"].astype(bool)
    good=np.isfinite(ref)&(ref>0);usable=good&np.isfinite(depth)
    err=np.abs(depth[usable]-ref[usable]);coverage=float(usable.sum()/max(1,good.sum()))
    med=float(np.median(err)) if len(err) else None;frac=float(np.mean(err<.05)) if len(err) else None
    intervals={int(k):int(v) for k,v in end["legal_pixels"].items()}
    rr=Counter(ids.flatten().tolist())
    semantic_error=sum(abs(v-rr.get(k,0)) for k,v in intervals.items())
    allowed=max(RULES["semantic_absolute_pixel_tolerance"],RULES["semantic_relative_pixel_tolerance"]*sum(intervals.values()))
    calibrated=bool(med is not None and coverage>=.99 and frac>=.99 and med<=.01 and semantic_error<=allowed)
    raw_counts=Counter(map(int,ids[mask]));names=Counter()
    for k,n in raw_counts.items():names[mesh.names.get(k,"unassigned")]+=n
    target={normalize(case["category"]),normalize(aliases[case["category"]])}
    named_excluded=sum(v for k,v in raw_counts.items() if k not in intervals and normalize(mesh.names.get(k,"")) in target)
    named_legal=sum(v for k,v in raw_counts.items() if k in intervals and normalize(mesh.names.get(k,"")) in target)
    return dict(row_sha256=case["row_sha256"],scene=case["scene"],row_index=case["row_index"],category=case["category"],arm=arm,
                mask_pixels=int(mask.sum()),geometry_and_pixel_counts_match=calibrated,depth_ref_coverage=coverage,
                depth_within_5cm=frac,median_depth_error_m=med,legal_ref_pixels=sum(intervals.values()),
                sum_instance_pixel_count_errors=semantic_error,allowed_pixel_error=allowed,
                exact_name_excluded_pixels=named_excluded,exact_name_legal_pixels=named_legal,
                majority_excluded_goal=bool(mask.any() and named_excluded/mask.sum()>.5),
                top_semantic_labels=names.most_common(8),top_instances=[(k,mesh.names.get(k,"unassigned"),n) for k,n in raw_counts.most_common(8)])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("scene_root",type=Path)
    p.add_argument("out",type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"protocol.json").write_text(json.dumps(RULES,indent=2))
    all_rows=[];checks=[]
    for source_name,panel_name,fold in [("ch4_source_views_20261211_f288","ch4_m3_expanded_review_20261212_a","fit"),
                                         ("ch4_source_views_20261211_g60","ch4_m3_g60_review_20261212_a","dev")]:
        src=a.root/source_name;panel=a.root/panel_name
        cases={r["row_sha256"]:r for r in rows(src/"outcomes.jsonl")};pr=json.loads((src/"protocol.json").read_bytes())
        samples={r["row_sha256"]:r for r in pr["samples"]}
        archive=rows(panel/"review_adjudication/adjudication.jsonl")
        enrolled=[r for r in archive if r["box_index"]==0 and r["outcome"] not in ("no_endpoint_box","empty_mask")]
        two={(v["row_sha256"],v["arm"],v["selected_idx"]) for v in rows(panel/"paired_effects/paired_decisions.jsonl")
             if v["method"]=="two_route" and v["state"]=="review_yes"}
        for scene in sorted({r["scene"] for r in enrolled}):
            group=[r for r in enrolled if r["scene"]==scene];cache={};sample=samples[group[0]["row_sha256"]]
            geometry=SemanticScene((a.scene_root/sample["scene_path"]).parent,scene)
            with gzip.open(sample["source"],"rt") as f:episodes=json.load(f)["episodes"]
            positive=[(sum(v["legal_pixels"].values()),k,arm) for k,case in cases.items() if case["scene"]==scene and case["acquired"]
                      for arm,v in case["branches"].items() if v["achieved"] and sum(v["legal_pixels"].values())>0]
            def get(k,arm):
                if (k,arm) not in cache:
                    case=cases[k]
                    cache[k,arm]=evaluate(src,samples[k],case,arm,episodes[case["row_index"]],geometry,pr["aliases"])
                return cache[k,arm]
            control=None
            if positive:
                n,k,arm=max(positive)
                x=get(k,arm);control=x["geometry_and_pixel_counts_match"]
                checks.append(dict(fold=fold,scene=scene,ref_pixels=n,control=x))
            else:checks.append(dict(fold=fold,scene=scene,ref_pixels=0,control=None))
            scene_records=[]
            for view in group:
                x=get(view["row_sha256"],view["arm"])
                scene_records.append(dict(**x,fold=fold,scene_positive_control=control,review_truth=view["truth"],
                    verdict=view["outcome"],score=view["score"],achieved=view["endpoint_achieved"],request_sha256=view["request_sha256"],
                    is_two_route_new_accept=(view["row_sha256"],view["arm"],view["box_index"]) in two))
            all_rows.extend(scene_records)
            out=a.out/(fold+"_"+scene+".jsonl")
            out.write_text("".join(json.dumps(x,allow_nan=False)+"\n" for x in scene_records))
            del geometry;gc.collect()
    summary={}
    for fold in ("fit","dev"):
        ff=[r for r in all_rows if r["fold"]==fold];cc=[x for x in checks if x["fold"]==fold]
        wrong=[r for r in ff if r["review_truth"]=="no_legal_overlap" and r["verdict"]=="yes"]
        verified=[r for r in wrong if r["geometry_and_pixel_counts_match"] and r["scene_positive_control"] is True]
        any_positive=[r for r in verified if r["majority_excluded_goal"]]
        news=[r for r in wrong if r["is_two_route_new_accept"]]
        vv=[r for r in any_positive if r["is_two_route_new_accept"]]
        summary[fold]=dict(reviewed_top_records=len(ff),scenes=len(cc),positive_controls_pass=sum(x["control"] is not None and x["control"]["geometry_and_pixel_counts_match"] for x in cc),
            wrong_yes=len(wrong),wrong_yes_with_two_calibrations=len(verified),wrong_yes_majority_excluded_goal_lower_bound=len(any_positive),
            wrong_yes_total_distinct_prefixes=len({x["row_sha256"] for x in wrong}),dominant_excluded_distinct_prefixes=len({x["row_sha256"] for x in any_positive}),
            wrong_yes_new_two_route=len(news),wrong_yes_new_two_route_dominant_excluded=len(vv),
            new_two_route_dominant_distinct_prefixes=len({x["row_sha256"] for x in vv}),
            lower_bound_by_category=Counter(r["category"] for r in any_positive))
    (a.out/"scene_controls.json").write_text(json.dumps(checks,indent=2,allow_nan=False))
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False));print(summary)


if __name__=="__main__":main()
