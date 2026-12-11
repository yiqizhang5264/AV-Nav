"""Test one source-only pose choice per triggered prefix against post-Qwen opportunities."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from expanded_review_effects import classify, endpoint_eval, method_opportunity, verified
from masked_view_updates import dump, require
from review_bridge import CHOICES, select


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "analysis", "panel", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    require((args.panel / "completed.json").is_file(), "Qwen panel incomplete")
    rows = jsonl(args.source / "outcomes.jsonl")
    pairs = {(x["row_sha256"], x["arm"]): x for x in jsonl(args.analysis / "pairs.jsonl")}
    reviews = {}
    for path in (args.panel / "reviews").glob("*.json"):
        x = json.loads(path.read_bytes())
        reviews[x["row_sha256"], x["arm"], x["box_index"]] = x
    counts = defaultdict(Counter)
    details = []
    for case in rows:
        k = case["row_sha256"]
        for choice in CHOICES:
            for method in ("strict", "two_route", "any_high"):
                c = counts[choice + "/" + method]
                c["all"] += 1
                if not case["acquired"]:
                    c["no_source_cue"] += 1
                    continue
                src = reviews.get((k, "stay", 0))
                box = case["branches"]["stay"]["detections"][0]["xyxy"]
                arm = select(choice, case, {"box": box})
                end = case["branches"][arm]
                pair = pairs[k, arm]
                policy = pair["methods"][method]
                c["source_cue"] += 1
                label = None
                if verified(src):
                    state = "source_already_accepted"
                elif arm == "stay":
                    state = "stay"
                elif not end["achieved"]:
                    state = "motion_incomplete"
                elif pair["signal"] == "same_observation":
                    state = "duplicate"
                else:
                    def read(idx):
                        return endpoint_eval(end, case, idx, arm, reviews)
                    state, truth = method_opportunity(policy, src, read)
                    require(state not in ("parse_failure", "review_unavailable"), "missing eligible Qwen decision")
                    if state in ("review_no", "review_yes"):
                        require(src is not None, "missing source Qwen")
                        label = classify((pair["source_truth"], pair["source_instance"]), truth)
                        c["requested_again"] += 1
                        c[state + "/" + label] += 1
                        if state == "review_yes" and pair["source_confidence"] < .8 and label == "same_legal":
                            c["new_same_legal_from_weak"] += 1
                c[state] += 1
                # Costs are descriptive only. For uncovered source reviews,
                # the historical Qwen response may have short-circuited motion.
                if src is not None and not verified(src):
                    c["nonaccepted_panel_prefixes"] += 1
                    c["commands_in_nonaccepted_panel"] += len(end["motions"])
                    c["distance_m_in_nonaccepted_panel"] += sum(m["moved_m"] for m in end["motions"])
                details.append(dict(scene=case["scene"], row_index=case["row_index"], row_sha256=k,
                                    category=case["category"], choice=choice, method=method, arm=arm,
                                    state=state, accepted_label=label if state=="review_yes" else None,
                                    source_score=pair["source_confidence"]))
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "summary.json", dict(counts=counts, n=len(rows), n_triggered=sum(r["acquired"] for r in rows)))
    with (args.out / "one_decision.jsonl").open("x", encoding="utf8") as handle:
        for item in details:
            handle.write(json.dumps(item, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
