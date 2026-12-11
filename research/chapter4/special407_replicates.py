"""Paired seed and movement-cost replication of every extra post-Qwen opportunity in 407."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from expanded_reviews import HELPER_SHA,WIRE_SHA,NativeTransport,endpoint,load_helper
from expanded_review_effects import classify
from lockbox_top_reviews import aliases_for,verify_record
from masked_view_updates import digest,dump,require,semantic_truth
from view_seed_stability import SEEDS,SeededTransport


def select(evaluation,trials,proto):
    ev=evaluation["labels"]; positives=evaluation["special_only"]; subjects=[];profiles={}
    samples={r["row_sha256"]:r for r in proto["samples"]}
    for pos in positives:
        k=pos["uid"];tr=trials[k];base=tr["branches"]["stay"]["detections"][0]
        require(not any(ev[k][x]["endpoint"]=="same_legal" for x in ("stay","forward")) and
                any(x["endpoint"]=="same_legal" for x in ev[k].values()),"positive contradicts original evaluation")
        options=[]
        for other,labels in ev.items():
            case=trials[other]
            if other==k or case["category"]!=tr["category"] or any(v["endpoint"]=="same_legal" for v in labels.values()):continue
            det=case["branches"]["stay"]["detections"][0]
            any_false=any(v["endpoint"]=="zero_overlap" for v in labels.values())
            special_false=any_false and all(labels[a]["endpoint"]!="zero_overlap" for a in ("stay","forward"))
            tier=0 if special_false else 1 if any_false else 2
            truth_miss=semantic_truth(det)[0]!=semantic_truth(base)[0]
            dd=abs(samples[k]["initial_geodesic"]-samples[other]["initial_geodesic"])
            distance=(tier,truth_miss,case["scene"]!=tr["scene"],abs(base["confidence"]-det["confidence"]),dd,other)
            options.append((distance,other))
        require(options,"no matched same-category reference")
        options.sort()
        z,other=options[0]
        subjects.extend([dict(key=k,role="extra_positive",matched_key=other),
                         dict(key=other,role=("extra_zero_overlap","zero_overlap","no_same_legal")[z[0]],matched_key=k)])
        profiles[k]=dict(tier_counts=Counter(o[0][0] for o in options),selected_match_key=other,
                         matching_key=list(z[:-1]))
    require(len(subjects)==6 and len({r["key"] for r in subjects})==6,"unexpected cohort")
    return subjects,profiles


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","archive","evaluation","out","deployment","helper","lock","prior"):p.add_argument(n,type=Path)
    p.add_argument("--prepare",action="store_true");a=p.parse_args()
    trials={r["row_sha256"]:r for r in map(json.loads,(a.source/"outcomes.jsonl").open())}
    proto=json.loads((a.source/"protocol.json").read_bytes());aliases=aliases_for(proto,[a.prior])
    ev=json.loads(a.evaluation.read_bytes());subjects,profiles=select(ev,trials,proto)
    plans=[dict(row_sha256=s["key"],arm=arm,box_index=0,roles=[s["role"]],matched=s["matched_key"]) for s in subjects
           for arm in trials[s["key"]]["branches"]]
    prereg=dict(seeds=list(SEEDS),positive_control="all special_only from frozen same_legal endpoint validation",
                control="same category, no released same_legal high-positive in any camera; prefer added zero-overlap absent stay/forward, then any erroneous confirmation, then no legal confirmation; within tier match source truth, scene, detector score, starting distance and hash",
                exposure="all 14 registered arms of each case; reached top box only, including below gate; never pool mutually exclusive acquisitions",
                evaluation_sha256=digest(a.evaluation.read_bytes()),sealed_sha256=digest((a.archive/"sealed.json").read_bytes()),
                subjects=subjects,matching=profiles,plans=plans)
    if a.prepare:
        a.out.mkdir(parents=True,exist_ok=False)
        for name in ("requests","reviews","masks"):(a.out/name).mkdir()
        dump(a.out/"prespecified.json",prereg);print("fixed",len(subjects),"prefixes",len(plans),"commands");return
    require(json.loads((a.out/"prespecified.json").read_bytes())==json.loads(json.dumps(prereg)),"case selection changed")
    helper=load_helper(a.helper,"special_native",HELPER_SHA)
    wire=load_helper(a.deployment/"vlm/server_wrapper.py","special_wire",WIRE_SHA)
    reviewer,parser=helper.native(a.deployment);reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    tx=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",a.out/"requests",[a.archive/"requests"],a.lock,False)
    lookup={}
    for n,s in enumerate(prereg["plans"]):
        key=s["row_sha256"];arm=s["arm"];case=trials[key];b=case["branches"][arm]
        original=ev["labels"][key][arm]
        for seed in SEEDS:
            path=a.out/"reviews"/f"{n:03d}_{seed}.json"
            if path.exists():
                v=json.loads(path.read_bytes())
            else:
                if b["achieved"]:
                    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(tx,seed)))
                    v=endpoint(s,case,a.source,reviewer,tx,aliases[case["category"]],wire,17662,a.out,False)
                else:v=dict(**s,status="unreached",achieved=False,rgb_sha256=b["rgb_sha256"])
                v.update(seed=seed);dump(path,v)
            require(v["row_sha256"]==key and v["arm"]==arm and v["seed"]==seed,"mismatched resume identity")
            if v["status"]=="reviewed":
                verify_record(v,a.source,case,reviewer,helper,aliases[case["category"]],a.out/"requests",seed)
                if b["detections"][0]["confidence"]>=.80 and seed==173:
                    require(v["request_sha256"]==original["request_sha"],"changed released seeded request")
            lookup[key,arm,seed]=v
    table=[]
    for s in subjects:
        k=s["key"];case=trials[k];src=semantic_truth(case["branches"]["stay"]["detections"][0])
        for arm,b in case["branches"].items():
            det=b["detections"][0] if b["detections"] else None;t=semantic_truth(det)
            link=classify(src,t);source_iou=next((v["mask_iou"] for v in det["gt"] if int(v["instance"])==src[1]),None) if det else None
            rx=[lookup[k,arm,sd] for sd in SEEDS]
            verdicts=[v["parsed"] if v["status"]=="reviewed" and v["parse_ok"] else
                      "invalid" if v["status"]=="reviewed" else v["status"] for v in rx]
            score=det["confidence"] if det else None
            entry=dict(key=k,role=s["role"],match=s["matched_key"],scene=case["scene"],row_index=case["row_index"],
                       category=case["category"],source_instance=src[1],arm=arm,score=score,truth=link,source_iou=source_iou,
                       actions=len(b["motions"]),distance_m=sum(m["moved_m"] for m in b["motions"]),achieved=b["achieved"],
                       xyz_m=b["body_world"],qwen=verdicts,requests=[v.get("request_sha256") for v in rx],
                       native_same=[bool(q=="yes" and link=="same_legal" and score is not None and score>=.8 and b["achieved"]) for q in verdicts],
                       forced_same=[bool(q=="yes" and link=="same_legal" and b["achieved"]) for q in verdicts],
                       native_wrong=[bool(q=="yes" and link=="no_legal_overlap" and score is not None and score>=.8 and b["achieved"]) for q in verdicts])
            table.append(entry)
    with (a.out/"all_camera_costs.jsonl").open("x") as f:
        for r in table:f.write(json.dumps(r,allow_nan=False)+"\n")
    done=list(lookup.values())
    dump(a.out/"completed.json",dict(n=len(done),record_status=Counter(x["status"] for x in done),
         reused_173_original=sum(x["seed"]==173 and Path(x.get("cache_origin") or ".").parent==a.archive/"requests" for x in done),
         unique_native_requests=len({x["request_sha256"] for x in done if x.get("request_sha256")}),
         provider_requests=sum(x["status"]=="reviewed" and not x["cached"] for x in done),case_table_sha256=digest((a.out/"all_camera_costs.jsonl").read_bytes())))
    print("completed",len(table),"camera endpoints")


if __name__=="__main__":main()
