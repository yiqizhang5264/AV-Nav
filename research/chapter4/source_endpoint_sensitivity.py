"""Report endpoint sensitivity on the same fixed actions, without reranking options."""
import argparse
import hashlib
import json
from pathlib import Path


def matching_boxes(endpoint, min_iou, instance=None):
    if not endpoint["achieved"]:
        return []
    return [p["confidence"] for p in endpoint["detections"]
            if any(g["mask_iou"]>=min_iou and (instance is None or instance==g["instance"]) for g in p["gt"])]


def summarize(rows):
    out = {}
    basic = ("stay","left","right","forward","diagonal_left","diagonal_right")
    for iou in (.25, .50, .75):
        by_key = {}
        for scope in ("any_legal","same_source"):
            records=[]
            for row in rows:
                if not row["acquired"]:
                    continue
                branches=row["branches"]
                src=max(branches["stay"]["detections"][0]["gt"],key=lambda g:g["mask_iou"])
                if scope=="same_source" and src["mask_iou"]<iou:
                    continue
                ident=src["instance"] if scope=="same_source" else None
                conf={k:max(matching_boxes(v,iou,ident),default=0.) for k,v in branches.items()}
                records.append((row["row_sha256"],conf))
            scores={}
            for cutoff in (.40,.60,.80):
                changed=[uid for uid,c in records if c["stay"]<cutoff and max(c.values())>=cutoff]
                extended=[uid for uid,c in records if max(c[k] for k in basic)<cutoff and max(c.values())>=cutoff]
                scores[str(cutoff)]=dict(n=len(records),stay_pass=sum(c["stay"]>=cutoff for _,c in records),
                    added_any_available_option=len(changed),added_over_small_pool=len(extended),added_uids=changed)
            by_key[scope]=dict(cutoffs=scores,confidence_improved_by_point_one=sum(max(c.values())-c["stay"]>=.10 for _,c in records))
        out[str(iou)]=by_key
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    data=args.source.read_bytes()
    rows=[json.loads(s) for s in data.splitlines()]
    with args.out.open("x") as f:
        json.dump(dict(episode_count=len(rows),triggers=sum(r["acquired"] for r in rows),source_sha256=hashlib.sha256(data).hexdigest(),
                       definition="Registered 0.8/0.5 remains the primary fixed endpoint. Grid diagnoses whether near-threshold signals, matching masks or command range change the oracle opportunity; no policy fitting or post hoc parameter selection.",grid=summarize(rows)),f,indent=2)
