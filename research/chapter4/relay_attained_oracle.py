"""Attainable same-instance evidence under the locked, executed shared action pool."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ray_relay_evaluate import ARMS, keyed, measure
from voxel_context_source import digest, put


OUTCOMES = ("matched", "strong", "direct", "strong_direct")
BUDGETS = (0, 1, 2, 4, None)


def indicators(observation, instance):
    m = measure(observation, instance, "legal")
    same = m["reached"] and m["same_source_iou"] >= .5
    return dict(matched=same, strong=same and m["top_confidence"] >= .8,
                direct=m["direct_same"], strong_direct=m["strong_direct_same"])


def feasible_witnesses(arms, budget, outcome):
    return sorted((a["cost"], name) for name, a in arms.items()
                  if (budget is None or a["cost"] <= budget) and a["indicators"][outcome])


def analyze(shared, primary, out):
    final = json.loads((shared/"endpoints/complete.json").read_text())
    joint = json.loads((shared/"locked/locked.json").read_text())
    reported = json.loads((primary/"summary.json").read_text())
    real_file = shared/"endpoints/outcomes.jsonl"
    plan_file = shared/"locked/choices.jsonl"
    if digest(real_file.read_bytes()) != final["sha"] or digest(plan_file.read_bytes()) != joint["choices_sha"]:
        raise ValueError("Joint action or endpoint seal is broken")
    if (reported["observed_endpoints"], reported["shared_choices"]) != (final["sha"], joint["choices_sha"]):
        raise ValueError("Primary action seal differs")
    cases = keyed(real_file)
    plans = keyed(plan_file)
    primary_rows = json.loads((primary/"rows.json").read_text())
    if len(primary_rows) != 180 or set(cases) != set(plans) or set(cases) != {r["uid"] for r in primary_rows}:
        raise ValueError("Primary denominator differs")
    details = []
    totals = {}
    groups = Counter()
    for row in primary_rows:
        groups[row.get("source_group",row["status"])] += 1
        if row.get("source_group") != "legal":
            continue
        uid = row["uid"]
        arms = {name: dict(cost=len(b["commands"]), commands=b["commands"], reached=b["achieved"],
                          indicators=indicators(b,row["source_id"]))
                for name,b in cases[uid]["branches"].items()}
        if len({tuple(a["commands"]) for a in arms.values()}) != len(arms):
            raise ValueError("Repeated physical command in single-source pool")
        controls = {arm:plans[uid]["controls"]["relay/"+arm] for arm in ARMS}
        rec = dict(uid=uid,scene=row["scene"],row_index=row["row_index"],category=row["category"],
                   instance=row["source_id"],arms=arms,controls=controls,outcomes={})
        for budget in BUDGETS:
            label = "all" if budget is None else str(budget)
            level = rec["outcomes"][label] = {}
            for outcome in OUTCOMES:
                witness = feasible_witnesses(arms,budget,outcome)
                base = arms[controls["relay_stay"]]["indicators"][outcome]
                direct = arms[controls["relay_forward"]]
                cheap = base or ((budget is None or direct["cost"] <= budget) and direct["indicators"][outcome])
                level[outcome] = dict(cheapest_witness=witness[0] if witness else None, at_stay=base,
                                      beyond_stay=bool(witness) and not base,beyond_stay_forward=bool(witness) and not cheap)
                s=totals.setdefault(label,{}).setdefault(outcome,Counter())
                s["eligible_legal_sources"] += 1
                s["any_observed_hit"] += bool(witness)
                s["already_at_stay"] += base
                s["increment_over_stay"] += bool(witness) and not base
                s["increment_over_best_of_stay_forward"] += bool(witness) and not cheap
                for arm,selected in controls.items():
                    observed=arms[selected]
                    hit=(budget is None or observed["cost"] <= budget) and observed["indicators"][outcome]
                    s[arm+"_increment_captured"] += hit and not base
                    s[arm+"_lost_stay_hit_in_budget"] += base and not hit
        details.append(rec)
    out.mkdir(parents=True,exist_ok=False)
    put(out/"rows.json",details)
    put(out/"summary.json",dict(registrations=len(cases),source_groups=groups,
        legal_individual_actions=sum(len(r["arms"]) for r in details),
        actual_scene_count=len({r["scene"] for r in details}),by_budget=totals,
        endpoints_sha=final["sha"],choices_sha=joint["choices_sha"],
        primary_sha=digest((primary/"rows.json").read_bytes())))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for flag in ("shared","primary","out"):
        parser.add_argument("--"+flag,type=Path,required=True)
    args=parser.parse_args()
    analyze(args.shared,args.primary,args.out)
