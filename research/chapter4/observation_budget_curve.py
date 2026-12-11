"""Measure reachable observation opportunity at matched native-action caps.

This evaluates finite action options; direct controls may stop using the budget
early, and these terminal camera observations are not complete policy returns.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from summarize_source_views import successful, identified


BUDGETS=(0,1,2,3,4,6,8,10,12,14,16,18,20)
DIRECT={"stay","forward","ahead2_aim","ahead4_aim"}


def analyze(rows):
    table={}
    for scope in ("any_legal","same_source"):
        curve={}
        for budget in BUDGETS:
            c=Counter()
            examples=[]
            for row in rows:
                if not row["acquired"]:
                    continue
                branches=row["branches"]
                initial=identified(branches["stay"])
                if scope=="same_source" and initial is None:
                    continue
                c["n_prefixes"]+=1
                identity=initial if scope=="same_source" else None
                eligible={k for k,b in branches.items() if len(b["commands"])<=budget}
                passed={k for k in eligible if successful(branches[k],identity)}
                direct_passed=bool(DIRECT&passed)
                c["stay_pass"]+=("stay" in passed)
                c["direct_pool_pass"]+=direct_passed
                c["full_pool_pass"]+=bool(passed)
                if passed and not direct_passed:
                    cheapest=min(passed,key=lambda k:(len(branches[k]["commands"]),k))
                    examples.append([row["row_sha256"],cheapest,len(branches[cheapest]["commands"])])
                c["controlled_views"]+=len(eligible)
                c["achieved_views"]+=sum(branches[k]["achieved"] for k in eligible)
            curve[str(budget)]={**c,"only_opportunity_beyond_direct":len(examples),"examples":examples}
        table[scope]=curve
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    d=json.loads((a.run/"complete.json").read_bytes())
    rows=[json.loads(s) for s in (a.run/"outcomes.jsonl").read_bytes().splitlines()]
    if len(rows)!=d["n"]:
        raise ValueError("Unfinished collection")
    with a.out.open("x") as f:
        json.dump(dict(n=len(rows),sweep_turns_total=sum(r["prefix"][-1]["right_turns"] for r in rows),
            definition="Matched upper budget on native actions from the first cue (yaw sweep sunk costs separately). Only actual executed, achieved candidate endpoints eligible. Direct includes hold and forward 0.25/0.5/1m with source-aim alignment if specified. Oracle opportunity and detection are not navigation success.",
            cost_curve=analyze(rows)),f,indent=2)
