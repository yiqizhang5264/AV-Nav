"""Plot-free counts of extra camera opportunities over progressively less restrictive controls."""
import argparse
from collections import Counter
import json
from pathlib import Path

from source_pair import digest,save


def examine(source,verifier):
    document=json.loads(verifier.read_text())
    labels=(document["labels"] if "labels" in document else
            {x["row_sha256"]:x["labels"] for x in document["records"] if x["acquired"]})
    if digest(source/"outcomes.jsonl")!=document.get("source_sha",document.get("endpoint_file_sha")):
        raise ValueError("Endpoint data differ")
    simple={"stay","forward"}
    approach=simple|{"ahead2_aim","ahead4_aim"}
    cheap=approach|{"left","right"}
    rows=[]
    counts=Counter()
    for r in map(json.loads,(source/"outcomes.jsonl").read_text().splitlines()):
        counts["registered"]+=1
        if not r["acquired"]:continue
        counts["source_triggered"]+=1
        uid=r["row_sha256"]
        measured=labels[uid]
        boxes=r["branches"]["stay"]["detections"][0]["gt"]
        counts["matched_source"]+=any(v["mask_iou"]>=.5 for v in boxes)
        accepted={a for a,v in measured.items() if v["endpoint"]=="same_legal"}
        if not accepted:continue
        all_known=set(measured)
        if not cheap.issubset(all_known):
            raise ValueError("Missing designated camera action")
        counts["any"]+=1
        for n,pool in (("stay_forward",simple),("self_centered_approach",approach),
                       ("approach_or_in_place_yaw",cheap)):
            counts[n]+=bool(pool&accepted)
        for budget in (1,2,3,5,7,10):
            affordable={a for a,v in measured.items() if v["planned_actions"]<=budget}
            counts[f"any_at_{budget}"]+=bool(affordable&accepted)
            counts[f"simple_at_{budget}"]+=bool(affordable&accepted&cheap)
        rows.append(dict(uid=uid,scene=r["scene"],row_index=r["row_index"],category=r["category"],
                         accepted_by_action_count=sorted((measured[a]["planned_actions"],a) for a in accepted),
                         beyond_stay_or_forward=not (accepted&simple),requires_beyond_simple=not (accepted&cheap)))
    return dict(counts=dict(counts),rows=rows,source_sha=digest(source/"outcomes.jsonl"),labels_sha=digest(verifier),
                meaning="Retrospective opportunities at reached images for the same initially matched legal instance. Not closed-loop navigation.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("source","verifier","out"):ap.add_argument(n,type=Path)
    a=ap.parse_args()
    result=examine(a.source,a.verifier)
    save(a.out,result)
    print(json.dumps(result["counts"]))
