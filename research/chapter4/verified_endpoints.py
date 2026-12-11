"""Measure real verifier decisions for a frozen action policy and its camera controls."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
from source_pair import digest,save
from paired_value import outcome
from value_report import report


def load_calls(archives):
    calls={}
    for arch in archives:
        if not (arch/"completed.json").is_file():raise ValueError("Incomplete verifier archive")
        for path in sorted((arch/"reviews").glob("*.json")):
            r=json.loads(path.read_text())
            if r["status"]!="reviewed" or r["box_index"]!=0:continue
            key=(r["row_sha256"],r["arm"])
            previous=calls.get(key)
            if previous and (r["request_sha256"],r["parsed"])!=(previous["request_sha256"],previous["parsed"]):
                raise ValueError(f"Non-equivalent archived verdicts for {key}")
            calls[key]=r
    return calls


def label(row,action,calls,root):
    b=row["branches"][action]
    top=b["detections"][0] if b["detections"] else None
    y,n=outcome(row["branches"]["stay"]["detections"][0]["gt"],b)
    if not b["achieved"] or not top or top["confidence"]<.8:
        return dict(endpoint=y,raw_value=n,measured_review=None,request_sha=None)
    call=calls[(row["row_sha256"],action)]
    if (call["rgb_sha256"]!=b["rgb_sha256"] or abs(call["score"]-top["confidence"])>1e-6 or
            not np.allclose(call["bbox"],top["xyxy"],atol=1e-4,rtol=0)):
        raise ValueError("Verifier was invoked on another RGB or box")
    with np.load(root/f'{row["scene"]}_{row["row_index"]}'/(action+".npz")) as data:
        import hashlib
        mask=data["predicted_mask"].astype(bool)
        if hashlib.sha256(mask.tobytes()).hexdigest()!=call["mask_sha256"]:
            raise ValueError("Archived contour input does not belong to the source mask")
    verdict=call["parsed"] if call["parse_ok"] else "invalid"
    return dict(endpoint=y if verdict=="yes" else f"{verdict}/{y}",
                raw_value=n if verdict=="yes" else 0,measured_review=verdict,request_sha=call["request_sha256"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("frozen_choices",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--archives",type=Path,nargs="+",required=True)
    a=p.parse_args()
    calls=load_calls(a.archives)
    choices=json.loads(a.frozen_choices.read_text())["records"]
    raw={r["row_sha256"]:r for r in map(json.loads,(a.source/"outcomes.jsonl").read_text().splitlines())}
    if set(raw)!={r["row_sha256"] for r in choices} or len(choices)!=len(raw):
        raise ValueError("Frozen choices do not cover the registered source population")
    results=[]
    traces=[]
    ceiling=Counter()
    coverage=Counter()
    for rec in choices:
        row=raw[rec["row_sha256"]]
        if row["acquired"]!=rec["acquired"]:raise ValueError("Changed source trigger")
        if not row["acquired"]:
            results.append(rec)
            continue
        labels={}
        for arm,b in row["branches"].items():
            v=label(row,arm,calls,a.source)
            v["planned_actions"]=len(b["commands"])
            coverage["opportunities"]+=1
            coverage["eligible_measured"]+=v["measured_review"] is not None
            labels[arm]=v
        yes={arm for arm,v in labels.items() if v["endpoint"]=="same_legal"}
        correct_cheap=bool(yes & {"stay","forward"})
        ceiling["same_legal_any_reached_frame"]+=bool(yes)
        ceiling["same_legal_stay_or_forward"]+=correct_cheap
        ceiling["special_only_vs_stay_forward"]+=bool(yes) and not correct_cheap
        if yes and not correct_cheap:
            traces.append(dict(uid=row["row_sha256"],scene=row["scene"],row_index=row["row_index"],
                 category=row["category"],special=sorted(yes),selected=rec["selected"],reference=rec["reference"]))
        results.append(dict(rec,labels=labels))
    stats=report(results)
    save(a.out,dict(source_sha=digest(a.source/"outcomes.jsonl"),frozen_action_sha=digest(a.frozen_choices),
         archive_sha=[digest(f/"frozen_panel.json") for f in a.archives],coverage=dict(coverage),
         oracle_ceiling=dict(ceiling),special_only_cases=traces,
         target="Real issued single red-contour verifier on achieved >=.80 top boxes; offline simulator legality only for scoring",
         summary=stats,records=results))
    print(json.dumps(dict(stats=stats,coverage=dict(coverage),oracle=dict(ceiling),cases=traces)))


if __name__=="__main__":main()
