"""Audit observation, request and action identity up to the first changed action."""
import argparse
import json
from pathlib import Path


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def draws_by_step(draws):
    result = {}
    for r in draws:
        result.setdefault(r["t"], []).append((r["request"], r["occurrence"], r["seed"], r["answer_sha256"]))
    return result


def compare(left, right, left_draws, right_draws):
    if not left or not right:
        raise ValueError("Both arms require at least one recorded action")
    first_action = first_sensor = first_draw = None
    left_requests, right_requests = draws_by_step(left_draws), draws_by_step(right_draws)
    for t, (a, b) in enumerate(zip(left, right)):
        if a["t"] != t or b["t"] != t or set(a["pre"]) != {"rgb","depth","gps","compass"} or set(a["pre"]) != set(b["pre"]):
            raise ValueError("Missing ordered RGB-D and pose observations")
        if a["pre"] != b["pre"] and first_sensor is None:
            first_sensor = t
        if left_requests.get(t, []) != right_requests.get(t, []) and first_draw is None:
            first_draw = t
        if a["action"] != b["action"]:
            first_action = t
            break
    return dict(first_changed_action=first_action,first_unequal_observation_before_action=first_sensor,
                first_unequal_request_or_response_before_action=first_draw,
                predecision_inputs_equal=first_sensor is None and first_draw is None,
                all_actions_equal=len(left)==len(right) and first_action is None,
                common_actions=min(len(left),len(right)) if first_action is None else first_action,
                diverging_actions=[left[first_action]["action"],right[first_action]["action"]] if first_action is not None else None)


def audit(baseline, comparator):
    record_name = "record.json"
    a, b = [json.loads((p/record_name).read_text()) for p in (baseline,comparator)]
    if (a["row_sha256"],a["uid"],a["seed"])!=(b["row_sha256"],b["uid"],b["seed"]):
        raise ValueError("Episode or seed mismatch")
    prefix=compare(lines(baseline/"prefix.jsonl"),lines(comparator/"prefix.jsonl"),
                   lines(baseline/"draws.jsonl"),lines(comparator/"draws.jsonl"))
    paths=[r["path_length_m"] for r in (a,b)]
    return dict(uid=a["uid"],arms=[a["arm"],b["arm"]],prefix=prefix,
                policy_first_opportunity=[a["first_changed_decision_opportunity"],b["first_changed_decision_opportunity"]],
                terminal_success=[a["success"],b["success"]],delta_spl=b["spl"]-a["spl"],
                delta_steps=b["action_count"]-a["action_count"],delta_review_calls=b["review_calls"]-a["review_calls"],
                delta_path_m=paths[1]-paths[0] if None not in paths else None)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("comparator",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    result=audit(args.baseline,args.comparator)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result))
