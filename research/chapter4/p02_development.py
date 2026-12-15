"""Register the complete, previously fixed 16-row development block for P0-2."""
from collections import Counter
import hashlib
import json
from pathlib import Path


DEV_SHA = "8af748e65274e2de32b6afbd2d90c6e40535c61c4c5cf6d88ffbbe6715413353"


def plan(cohorts):
    data = (cohorts / "development.jsonl").read_bytes()
    registry = (cohorts / "register.json").read_bytes()
    meta = json.loads(registry)["queues"]["development"]
    if hashlib.sha256(data).hexdigest() != DEV_SHA or meta["file_sha256"] != DEV_SHA:
        raise ValueError("Development queue changed since original registration")
    rows = [dict(json.loads(line), offset=i) for i, line in enumerate(data.splitlines())]
    if (len(rows) != 16 or len({x["uid"] for x in rows}) != 16
            or sorted(Counter(x["scene"] for x in rows).values()) != [4, 4, 4, 4]
            or Counter(x["category"] for x in rows) != meta["categories"]):
        raise ValueError("Expected the entire original 16-row development block")
    for row in rows:
        if (row["cohort"] != "development" or Path(row["source"]).parent.parent.name != "train"
                or row["uid"] != f'hm3dv1/train/{row["scene"]}/{row["row_index"]}'):
            raise ValueError("Unexpected training row or identity")
    return dict(schema="ch4-p02-dev16-v1", cohort="development", cohort_sha256=DEV_SHA,
                registry_sha256=hashlib.sha256(registry).hexdigest(), rows=rows,
                offsets=list(range(16)), step_budget=500, seed=100,
                selection="All 16 in file order. Retain unreachable, no-box, no-turn and zero-change cases.",
                question="Does one recent-surface reorientation improve natural terminal outcomes?",
                endpoint="Native STOP or 500 actions. Two fresh arms. No forced triggers.",
                scope="Development only. Earlier controlled camera observations exist for this cohort.",
                analysis="Report paired gains and losses, SPL and cost, including identical actions. "
                         "Report technically unbound pairs separately and preserve the original denominator.")
