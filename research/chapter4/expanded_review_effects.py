"""Read complete expanded reviews; quantify post-Qwen opportunities under fixed referral rules."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from masked_view_updates import digest,dump,require,semantic_truth


def yes(review):
    return bool(review and review["status"]=="reviewed" and review["parse_ok"] and review["parsed"]=="yes")


def verified(review):
    return bool(yes(review) and review["score"]>=.8)


def classify(source_truth,end_truth):
    s,sid=source_truth
    t,tid=end_truth
    if t=="true" and s=="true":
        return "same_legal" if sid==tid else "different_legal"
    if t=="true":return "legal_source_uncertain"
    return t


def endpoint_eval(raw,case,box,arm,lookup):
    item=lookup.get((case["row_sha256"],arm,box))
    if item is None or item["status"]!="reviewed":
        return item,("unknown",None)
    if item["mask_origin"]!="archived":
        # Evaluator stored the original mask's overlap but not its pixels. A
        # recomputed lower box is retained without a direct pixel truth label.
        return item,("unknown_regenerated",None)
    truth=semantic_truth(raw["detections"][box]) if item["mask_pixels"] else ("unknown",None)
    return item,truth


def method_opportunity(method_row, source, endpoint_native_read):
    if verified(source):
        return "source_already_accepted",None
    idx=method_row["endpoint_index"]
    if idx is None and method_row["action"]=="already_eligible":
        idx=0
    if idx is None:
        return "not_referred",None
    review,truth=endpoint_native_read(idx)
    if not review or review["status"]!="reviewed":
        return "review_unavailable",None
    if not review.get("parse_ok"):
        return "parse_failure",None
    if not verified(review):
        return "review_no",truth
    return "review_yes",truth


def cluster(data,observed,events):
    """Bootstrap actual scenes. Sparse-event intervals are descriptive."""
    scenes=sorted({x["scene"] for x in data})
    counts=np.array([sum(x["scene"]==s for x in data) for s in scenes])
    cases=defaultdict(set)
    for x in data:cases[x["scene"]].add(x["row_sha256"])
    rng=np.random.default_rng(6201211)
    idx=rng.integers(0,len(scenes),(4000,len(scenes)))
    agg={}
    for name in events:
        se={m:np.array([len(observed[m][name] & cases[s]) for s in scenes]) for m in ("strict","two_route","any_high")}
        row=dict(unique={m:int(x.sum()) for m,x in se.items()})
        for other in ("strict","any_high"):
            d=se["two_route"]-se[other]
            row["two_route_minus_"+other]=dict(delta=int(d.sum()),
                percentage_points=100*float(d.sum())/len(data),
                percentile_95=np.percentile(100*d[idx].sum(axis=1)/counts[idx].sum(axis=1),[2.5,97.5]).tolist())
        agg[name]=row
    return dict(n=len(data),scenes=len(scenes),events=agg)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","analysis","panel","out"):ap.add_argument(arg,type=Path)
    ap.add_argument("--previous",type=Path,nargs="*",default=[])
    args=ap.parse_args()
    require((args.panel/"completed.json").is_file(),"Qwen panel incomplete")
    reviews=[json.loads(f.read_bytes()) for f in sorted((args.panel/"reviews").glob("*.json"))]
    frozen=json.loads((args.panel/"frozen_panel.json").read_bytes())
    panel=frozen["candidate_records"]
    require(len(panel)==len(reviews) and all(all(r[k]==p[k] for k in p) for p,r in zip(panel,reviews)),"invalid responses")
    lookup={(r["row_sha256"],r["arm"],r["box_index"]):r for r in reviews}
    data={x["row_sha256"]:x for x in map(json.loads,(args.source/"outcomes.jsonl").read_bytes().splitlines())}
    pairs=[json.loads(x) for x in (args.analysis/"pairs.jsonl").read_bytes().splitlines()]
    by_pair={(r["row_sha256"],r["arm"]):r for r in pairs}
    stats=defaultdict(Counter)
    unique=defaultdict(lambda:defaultdict(set))
    details=[]
    for r in pairs:
        k,arm=r["row_sha256"],r["arm"];case=data[k]
        if arm=="stay" or not r["endpoint_achieved"] or r["signal"]=="same_observation":continue
        source=lookup.get((k,"stay",0))
        source_truth=(r["source_truth"],r["source_instance"])
        for m,mr in r["methods"].items():
            if source is None:
                require(mr["endpoint_index"] is None and mr["action"]!="already_eligible",
                        "eligible prefix missing its source control")
                stats[m+"_status"]["no_eligible_referral_prefix"]+=1
                continue
            def read(idx):return endpoint_eval(case["branches"][arm],case,idx,arm,lookup)
            state,truth=method_opportunity(mr,source,read)
            stats[m+"_status"][state]+=1
            if state not in ("review_no","review_yes"):continue
            label=classify(source_truth,truth)
            stats[m+"_"+state][label]+=1
            prior_weak=r["source_confidence"]<.8
            if state=="review_yes":
                unique[m][label].add(k)
                if label in ("same_legal","different_legal","legal_source_uncertain"):
                    unique[m]["any_legal"].add(k)
                    if prior_weak and label=="same_legal":unique[m]["new_same_legal_weak"].add(k)
                elif label=="no_legal_overlap":
                    unique[m]["wrong"].add(k)
            details.append(dict(scene=case["scene"],row_sha256=k,row_index=case["row_index"],category=case["category"],
                                arm=arm,method=m,state=state,truth=label,source_score=r["source_confidence"],
                                source_review=(source or {}).get("parsed"),source_weak=prior_weak,
                                selected_idx=mr["endpoint_index"] if mr["endpoint_index"] is not None else 0))
    subjects=sorted({r["row_sha256"] for r in reviews})
    controls=defaultdict(Counter)
    for k in subjects:
        case=data[k];raw=case["branches"];src,src_truth=endpoint_eval(raw["stay"],case,0,"stay",lookup)
        fix=next(r["arm"] for r in reviews if r["row_sha256"]==k and "fixed_control" in r["roles"])
        for policy,arm in [("stay","stay"),("direct","forward"),("fixed",fix)]:
            end,end_truth=endpoint_eval(raw[arm],case,0,arm,lookup)
            for rule in ("native","repeat_endpoint","repeat_double_yes"):
                c=controls[policy+"/"+rule]
                c["prefixes"]+=1;requested=set()
                d=None
                if src["status"]=="reviewed" and src["score"]>=.8:
                    requested.add(src["request_sha256"])
                if verified(src):
                    d=src_truth
                elif arm!="stay" and raw[arm]["achieved"] and end and end["status"]=="reviewed" and by_pair[(k,arm)]["signal"]!="same_observation":
                    via=end["score"]>=.8
                    if not via and rule!="native" and by_pair[(k,arm)]["geometry"]["associated"]:
                        via=True
                        if rule=="repeat_double_yes":
                            if src["status"]=="reviewed":requested.add(src["request_sha256"])
                            via=yes(src)
                    if via:
                        requested.add(end["request_sha256"])
                        if yes(end): d=end_truth
                label=classify(src_truth,d) if d is not None else "unresolved"
                c[label]+=1;c["calls"]+=len(requested)
    events=("new_same_legal_weak","same_legal","any_legal","wrong")
    # Nontriggered scenes can still be pilot scenes. Use the exact previous
    # protocols for every denominator instead of inferring them from events.
    prev=[]
    for pp in args.previous:
        prev.extend(json.loads(pp.read_bytes())["samples"])
    records=list(data.values())
    results=dict(all=cluster(records,unique,events),conditional_controls=dict(controls),conditioned_prefixes=len(subjects),
                 counts=dict(stats),qwen_completion=json.loads((args.panel/"completed.json").read_bytes()),
                 panel_sha256=digest((args.panel/"frozen_panel.json").read_bytes()))
    if prev:
        old_scene={r["scene"] for r in prev}
        fresh=[r for r in records if r["scene"] not in old_scene]
        if fresh:results["new_scene"]=cluster(fresh,unique,events)
    args.out.mkdir(parents=True,exist_ok=False)
    dump(args.out/"summary.json",results)
    with (args.out/"paired_decisions.jsonl").open("x",encoding="utf8") as f:
        for r in details:f.write(json.dumps(r,allow_nan=False)+"\n")
    print(len(records),"episodes",len(pairs),"trajectories",len(reviews),"review records")


if __name__=="__main__":
    main()
