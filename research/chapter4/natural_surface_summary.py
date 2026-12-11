"""Score every native natural-trajectory goal while keeping incomplete inventories and seed identity explicit."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from source_pair import digest,save


def group(b,complete):
    if b["status"]!="observed":return b["status"]
    if not b["horizontal"]:return "unknown_pitch"
    trials=b["trials"]
    if len(trials)!=3:return "unknown_depth"
    values=[]
    for trial in trials:
        goal=trial["native"].get("goal")
        if not goal:values.append(("no_point",None));continue
        surface=goal["surface"]
        if surface=="other_labelled" and not complete:surface="incomplete_inventory"
        if surface=="legal":
            surface="same_legal_as_endpoint_mask" if goal["visible_id"]==b["matched"] else "other_legal_or_source_uncertain"
        values.append((surface,goal["visible_id"] if surface in ("same_legal_as_endpoint_mask","other_legal_or_source_uncertain","other_labelled") else None))
    return values[0][0] if len(set(values))==1 else "mixed_seeds"


def run(surfaces,source,out):
    out.mkdir(exist_ok=False,parents=True)
    rows=[];totals=defaultdict(Counter)
    plan=json.loads((source/"plan.json").read_text())
    for i,uid in enumerate(plan["ids"]):
        name=f"{i:03d}_{uid.replace(':','_')}.json"
        record=json.loads((surfaces/name).read_text());raw=json.loads((source/name).read_text())
        if record["source_sha"]!=digest(source/name):raise ValueError("Different natural camera")
        arm={}
        for k,b in record["branches"].items():
            g=group(b,raw["full_legal_inventory"])
            arm[k]=dict(surface=g,review=b["review"],mask=b.get("mask_role"))
            totals[k+"/all"][g]+=1;totals[k+"/"+str(b["review"])][g]+=1
        rows.append(dict(uid=uid,status=record["status"],original_success=record["original_success"],
                         complete=raw["full_legal_inventory"],arms=arm))
    save(out/"rows.json",rows)
    save(out/"summary.json",dict(registered=len(rows),counts=totals,source=digest(surfaces/"summary.json"),code=digest(Path(__file__)),
         scope="A point on a labelled surface outside the mapped legal set is certified nonlegal only with a complete inventory. A strict match requires identical surface ID for all three native seeds at their actually returned goal. Source/forward/original offsets can bind different legal instances."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("surfaces","source","out"):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.surfaces,a.source,a.out)
