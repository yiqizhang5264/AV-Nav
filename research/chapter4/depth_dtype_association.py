"""Tabulate frozen dtype exposure by source first-mask association."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path


def tab(frozen,root):
    rows=json.loads(frozen.read_text())
    ds=[json.loads(line) for line in (root/"outcomes.jsonl").read_text().splitlines()]
    ep={r["row_sha256"]:r for r in ds}
    if len(ds)!=len(ep) or set(ep)!={r["row_sha256"] for r in rows}:
        raise ValueError("Source manifest identities differ")
    counts=defaultdict(Counter)
    for r in rows:
        e=ep[r["row_sha256"]]
        if not e["acquired"]:
            if r["status"]!="no_saved_cue":raise ValueError("Missing source cannot have an acquired input")
            counts["no_source_cue"]["n"]+=1
            continue
        if r["status"]!="usable":
            counts[r["status"]]["n"]+=1
            continue
        stay=e["branches"]["stay"]
        if stay["rgb_sha256"]!=r["source_rgb"]:raise ValueError("Source RGB changed")
        iou=max((v["mask_iou"] for v in stay["detections"][0]["gt"]),default=0)
        group="legal" if iou>=.5 else "partial" if iou>0 else "zero"
        c=counts[group];c["n"]+=1;c["any"]+=r["mask_cast_zero"]>0
        c["majority"]+=r["mask_cast_zero"]>=r["mask_pixels"]*.5
        c["entire"]+=r["mask_cast_zero"]==r["mask_pixels"]
    return counts


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("audit","fit","development","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    with a.out.open("x") as f:json.dump({k:tab(a.audit/(k+".json"),x) for k,x in [("fit",a.fit),("development",a.development)]},f,indent=2)
