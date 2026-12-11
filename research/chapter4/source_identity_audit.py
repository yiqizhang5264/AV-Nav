"""Determine which frozen first cues spatially agree with legal target instances."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from summarize_source_views import successful


def audit(rows):
    total=Counter()
    bands=defaultdict(Counter)
    oracle=defaultdict(Counter)
    for r in rows:
        if not r["acquired"]:
            continue
        b=r["branches"]["stay"]
        top=b["detections"][0]
        iou=max(g["mask_iou"] for g in top["gt"])
        visible=sum(b["legal_pixels"].values())
        if visible==0:
            state="no_legal_pixels"
        elif iou==0:
            state="legal_pixels_but_no_overlap"
        elif iou<.5:
            state="overlap_below_0.5"
        else:
            state="matched_legal"
        band="<0.40" if top["confidence"]<.4 else ("0.40_to_less_than_0.80" if top["confidence"]<.8 else ">=0.80")
        total[state]+=1
        bands[band][state]+=1
        direct=successful(b)
        any_future=any(successful(view) for view in r["branches"].values())
        oracle[state].update(n=1,source_pass=int(direct),new_any_legal_under_oracle=int(not direct and any_future))
    return dict(n=len(rows),triggered=sum(total.values()),source_states=total,states_by_confidence=bands,oracle_by_source_state=oracle,
                interpretation="Labels refer to protocol-admissible semantic object IDs only. No legal target pixels is not proof that an object of the same visual category is absent. Overlap can also fail because of segmentation or identity ambiguity.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=[json.loads(s) for s in (a.run/"outcomes.jsonl").read_bytes().splitlines()]
    if len(rows)!=json.loads((a.run/"complete.json").read_bytes())["n"]:
        raise ValueError("Incomplete run")
    with a.out.open("x") as f:json.dump(audit(rows),f,indent=2)
