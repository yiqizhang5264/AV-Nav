"""Replay detection-to-review gates on real, individually acquired Qwen-labelled views.

Only one branch of a given prefix may be traversed in a readout. The archive's
forced below-threshold reviews are exposed only if that rule requests them.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from masked_view_updates import digest, dump, load_snapshot, require


RULES=("single_frame","repeat_then_review","repeat_two_yes")
CHOICES=("stay","direct_forward","fixed_center_turn","frozen_geometry","frozen_moving_geometry")


def decision(rule,src,end,distinct,achieved,associated):
    calls=set()
    def yes(v):
        if v["status"]!="reviewed":
            return False
        calls.add(v["request_sha256"])
        return bool(v["parse_ok"] and v["parsed"]=="yes")
    if src["status"]!="reviewed":
        return "unresolved",None,calls
    source_eligible=src["confidence"]>=.8
    if source_eligible and yes(src):
        return "accept_source",src,calls
    if not achieved or not distinct or end["status"]!="reviewed":
        return "unresolved",None,calls
    if end["confidence"]>=.8:
        return ("accept_endpoint",end,calls) if yes(end) else ("unresolved",None,calls)
    if rule=="single_frame" or not associated:
        return "unresolved",None,calls
    if rule=="repeat_two_yes" and not yes(src):
        return "unresolved",None,calls
    return ("accept_endpoint",end,calls) if yes(end) else ("unresolved",None,calls)


def accepted_kind(accepted,src):
    if accepted is None:return "unresolved"
    if accepted.get("best_legal_iou") is None or accepted.get("mask_pixels",0)==0:
        return "unknown"
    if accepted["best_legal_iou"] >= .50:
        if src.get("source_legal_instance") is not None:
            return "correct_same" if accepted["endpoint_legal_instance"]==src["source_legal_instance"] else "other_legal"
        return "legal_unbound_source"
    if accepted["best_legal_iou"]==0:return "zero_legal_overlap"
    return "partial_overlap"


def left_or_right(box,width=640):
    return "left" if (box[0]+box[2])/2 <= width/2 else "right"


def select(choices,trial,source):
    # scores were published on disk from source RGB-D before any branch motion.
    if choices=="stay" or not trial["acquired"]:return "stay"
    if choices=="fixed_center_turn":return left_or_right(source["box"])
    if choices=="direct_forward":return "forward"
    scores=trial["frozen_ranks"]["scores"]
    if choices=="frozen_geometry":return trial["frozen_ranks"]["chosen"]
    return min((k for k in scores if k!="stay"),key=lambda k:(-scores[k],len(trial["branches"][k]["commands"]),k))


def check_binding(r,branch,root,folder):
    if r["status"]!="reviewed":return
    require(r["input_root"]==str(root),"Qwen record input path mismatch")
    require(r["rgb_sha256"]==branch["rgb_sha256"],"Qwen and Habitat RGB mismatch")
    _,mask=load_snapshot(folder,r["branch"],branch)
    require(r["mask_sha256"]==digest(mask.tobytes()),"Qwen mask mismatch")
    req=json.loads(Path(r["raw_record"]).read_bytes())
    require(r["request_sha256"]==req["request_sha256"] and
            r["jpeg_sha256"]==req["jpeg_sha256"] and r["prompt_sha256"]==req["prompt_sha256"]
            and r["parse_ok"]==req["parse_ok"] and r["parsed"]==req["parsed"],"review provenance mismatch")


def run_fold(root,geometry,review,fold):
    meta=json.loads((root/"protocol.json").read_bytes())
    trials=[json.loads(x) for x in (root/"outcomes.jsonl").read_bytes().splitlines()]
    require(len(trials)==len(meta["samples"])==json.loads((root/"complete.json").read_bytes())["n"],"incomplete source")
    all_geom=[json.loads(x) for x in (geometry/"pairs.jsonl").read_bytes().splitlines()]
    geoms={(g["row_sha256"],g["arm"]):g for g in all_geom}
    refs={(r["row_sha256"],r["branch"]):r for r in review if r["fold"]==fold and r["study"]=="complete_six_plans"}
    require(len(refs)==len(trials)*6,"incomplete reviewer coverage")
    details=[];pool=[]
    for tr in trials:
        uid=tr["row_sha256"];src=refs[(uid,"stay")]
        folder=root/(tr["scene"]+"_"+str(tr["row_index"]))
        for branch,ep in tr["branches"].items():
            r=refs[(uid,branch)]
            check_binding(r,ep,root,folder)
            g=geoms[(uid,branch)]
            require(g["endpoint_rgb_sha256"]==ep["rgb_sha256"] and g["endpoint_depth_sha256"]==ep["depth_sha256"],"geometry endpoint mismatch")
        def record(choice,k):
            end=refs[(uid,k)]
            g=geoms.get((uid,k),{})
            ep=tr["branches"].get(k,{})
            src_ep=tr["branches"].get("stay",{})
            distinct=ep.get("rgb_sha256")!=src_ep.get("rgb_sha256") or ep.get("depth_sha256")!=src_ep.get("depth_sha256")
            outcomes={}
            for rule in RULES:
                state,accepted,calls=decision(rule,src,end,distinct,bool(ep.get("achieved")),g.get("geometry",{}).get("associated",False))
                outcomes[rule]=dict(state=state,adjudication=accepted_kind(accepted,src),n_review_calls=len(calls),
                                    request_keys=sorted(calls),accepted_request=accepted.get("request_sha256") if accepted else None)
            return dict(scene=tr["scene"],row_sha256=uid,row_index=tr["row_index"],category=tr["category"],fold=fold,
                choice=choice,branch=k,triggered=tr["acquired"],achieved=ep.get("achieved"),new=distinct,
                n_commands=len(ep.get("commands",[])),source_score=src.get("confidence"),end_score=end.get("confidence"),
                source_review=src.get("parsed"),end_review=end.get("parsed"),end_iou=end.get("best_legal_iou"),
                source_instance=src.get("source_legal_instance"),endpoint_instance=end.get("endpoint_legal_instance"),
                associated=g.get("geometry",{}).get("associated",False),outcomes=outcomes)
        for choice in CHOICES:
            details.append(record(choice,select(choice,tr,src)))
        for k in meta["plans"]:
            pool.append(record("option_pool",k))
    return details,pool


def compact(rows,pool):
    stats={}
    for fold in ("fit","development"):
        tbl=defaultdict(Counter)
        for r in rows:
            if r["fold"]!=fold:continue
            for rule,out in r["outcomes"].items():
                row=tbl[r["choice"]+"/"+rule]
                row["n_episodes"]+=1
                row[out["adjudication"]]+=1
                row["n_review_calls"]+=out["n_review_calls"]
                row["n_observation_moves"]+= r["n_commands"] if out["state"]!="accept_source" else 0
                if r["choice"]!="stay" and out["state"]=="accept_endpoint":
                    row["new_"+out["adjudication"]]+=1
        options=defaultdict(set)
        for r in pool:
            if r["fold"]!=fold:continue
            for rule,out in r["outcomes"].items():
                if out["state"]=="accept_endpoint":
                    options[rule+"/"+out["adjudication"]].add(r["row_sha256"])
        stats[fold]=dict(policies=tbl,finite_pool_distinct_newly_accepted={k:len(v) for k,v in options.items()})
    return stats


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("reviews","fit","fit_geometry","dev","dev_geometry","out"):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    src=args.reviews/"reviews.jsonl"
    reviews=[json.loads(x) for x in src.read_bytes().splitlines()]; rows=[];pool=[]
    for root,geom,fold in [(args.fit,args.fit_geometry,"fit"),(args.dev,args.dev_geometry,"development")]:
        det,base=run_fold(root,geom,reviews,fold);rows.extend(det);pool.extend(base)
    # Extended crossing rows were preselected by GT. Keep them as a diagnostic
    # case list and exclude them from every policy denominator above.
    targeted=[r for r in reviews if r["study"]=="gt_selected_new_crossing"]
    targeted_results=[]
    for r in targeted:
        rt=Path(r["input_root"]);folder=rt/(r["scene"]+"_"+str(r["row_index"]))
        case=json.loads((folder/"result.json").read_bytes())
        ep=case["branches"][r["branch"]];check_binding(r,ep,rt,folder)
        targeted_results.append({k:r.get(k) for k in ("scene","row_index","category","branch","confidence",
                                  "best_legal_iou","endpoint_legal_instance","parsed","parse_ok","request_sha256")})
    args.out.mkdir(parents=True,exist_ok=False)
    for name,data in [("policies",rows),("all_options",pool)]:
        with (args.out/(name+".jsonl")).open("x",encoding="utf-8") as f:
            for r in data:f.write(json.dumps(r,allow_nan=False)+"\n")
    results=compact(rows,pool)
    results["targeted_only"]=targeted_results
    results["review_records_sha256"]=digest(src.read_bytes())
    results["methods"]="Source-first sequential readout; real original prompt and parser. Extra subthreshold calls are diagnostic; upstream native state-dependent invocation, map admission and STOP are not replayed."
    dump(args.out/"summary.json",results)
    print("policies",len(rows),"option rows",len(pool),"targeted",len(targeted))


if __name__=="__main__":
    main()
