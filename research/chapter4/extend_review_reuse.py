"""Register every original cold-review sequence outside the completed diagnostic sample."""
import argparse
from collections import Counter
import json
from pathlib import Path
from source_pair import digest,save


def run(census,completed,out):
    plan=json.loads((census/"physical_registration.json").read_text())
    pilot=json.loads((completed/"summary.json").read_text())
    if pilot["registered"]!=40 or sum(pilot["status"].values())!=40:raise ValueError("Pilot incomplete")
    selected={x["uid"] for x in plan["rows"]}
    rows=[q for q in map(json.loads,(census/"episodes.jsonl").open()) if q["status"]=="later_unreviewed_cloud"]
    if len(rows)!=344 or len(selected)!=40 or not selected.issubset({x["uid"] for x in rows}):
        raise ValueError("Mismatch with full historical census")
    remainder=sorted((q for q in rows if q["uid"] not in selected),key=lambda q:(q["scene"],q["uid"]))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"physical_registration.json",dict(rows=remainder,pilot=digest(census/"physical_registration.json"),
         pilot_completed=digest(completed/"summary.json"),complete_census=digest(census/"episodes.jsonl"),
         counts=dict(Counter(q["scene"] for q in remainder)),
         design="Exhaustive continuation on all 304 remaining original episodes. Reuse exactly the same physical source and next-write binding, unique native strong YOLO and SAM requirement, fixed Qwen prompt and 173 seed, frozen geometry rules, incomplete data retained. No training or threshold revisions. Report pilot and extension separately before joint census."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("census","completed","out"):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.census,a.completed,a.out)
