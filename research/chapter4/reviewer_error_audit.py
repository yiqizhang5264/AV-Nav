"""Audit the real single-contour verifier's yes/no answers on the locked panel."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from expanded_review_effects import endpoint_eval, yes
from masked_view_updates import dump, require


def group_scores(score):
    if score < .8:
        return "below_original_gate"
    if score < .9:
        return "gate_to_0.9"
    return "at_least_0.9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "panel", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    require((args.panel / "completed.json").is_file(), "Qwen panel incomplete")
    raw = {r["row_sha256"]: r for r in map(json.loads, (args.source / "outcomes.jsonl").read_bytes().splitlines())}
    reviews = [json.loads(f.read_bytes()) for f in sorted((args.panel / "reviews").glob("*.json"))]
    lookup = {(r["row_sha256"], r["arm"], r["box_index"]): r for r in reviews}
    grouped = defaultdict(Counter)
    audit = []
    for record in reviews:
        k, arm, box = record["row_sha256"], record["arm"], record["box_index"]
        case = raw[k]
        endpoint = case["branches"][arm]
        review, (truth, instance) = endpoint_eval(endpoint, case, box, arm, lookup)
        eligible = review["status"] == "reviewed" and review["parse_ok"]
        if not eligible:
            verdict = review["status"] if review["status"] != "reviewed" else "parse_failure"
        else:
            verdict = "yes" if yes(review) else "no"
        # Each row belongs to exactly one group on each of the axes. The panel
        # is enriched in referrals: counts do not estimate general precision.
        on_axis = ["all", "category/" + case["category"], "pose/" + ("source" if arm == "stay" else "endpoint"),
                   "motion/" + ("completed" if endpoint["achieved"] else "incomplete")]
        if eligible:
            on_axis.append("score/" + group_scores(review["score"]))
        for axis in on_axis:
            grouped[axis][truth + "/" + verdict] += 1
        audit.append(dict(scene=case["scene"], row_index=case["row_index"], row_sha256=k, category=case["category"],
                          arm=arm, box_index=box, score=review.get("score"), outcome=verdict,
                          endpoint_achieved=endpoint["achieved"], truth=truth, instance=instance,
                          request_sha256=review.get("request_sha256")))
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "confusion.json", grouped)
    with (args.out / "adjudication.jsonl").open("x", encoding="utf8") as f:
        for row in audit:
            f.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
