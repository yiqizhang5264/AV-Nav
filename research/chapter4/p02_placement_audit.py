"""Compare the truncated GPU3 trace and the restarted GPU2 trace without mixing outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import time


def read(path):
    return json.loads(path.read_text())


def load_prefix(arm):
    rows = lines(arm / "prefix.jsonl")
    if [r["t"] for r in rows] != list(range(len(rows))):
        raise ValueError("Noncontiguous observations")
    return rows


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True)
            if line.endswith("\n") and line.strip()]


def measurements(arm, prefix, limit):
    draws = [q for q in lines(arm / "draws.jsonl") if q["t"] < limit]
    actual = lines(arm / "pilot_qwen_draws.jsonl")[:len(draws)]
    if [(x["seed"], x["answer_sha256"]) for x in draws] != [(x["seed"], x["answer_sha256"]) for x in actual]:
        raise ValueError("Unmatched review event")
    keys = [(x["t"], x["request"], x["occurrence"], x["seed"], x["answer_sha256"]) for x in draws]
    launch = read(arm / "launch.json")
    elapsed = [p["elapsed_s"] for p in prefix[:limit]]
    return dict(attempt=str(arm), gpu=launch["gpu"], commit=launch["commit"],
                mean_policy_s=mean(elapsed), median_policy_s=median(elapsed),
                review_steps=[q["t"] for q in draws], logical_calls=len(draws),
                cache_hits=sum(q["reused"] for q in actual),
                uncached_elapsed_s=[q["elapsed_s"] for q in actual if not q["reused"]]), keys


def compare(prior, current, limit):
    left, right = load_prefix(prior), load_prefix(current)
    if limit < 1 or min(len(left), len(right)) < limit:
        raise ValueError("Insufficient common prefix")
    for f in ("identity.json", "selected_live.json"):
        if read(prior / f) != read(current / f):
            raise ValueError("Start mismatch")
    a, b = [read(p / "launch.json") for p in (prior, current)]
    for key in ("policy_sha256", "runtime", "ports", "arm", "step_budget", "source_manifest", "render_gpu"):
        if a[key] != b[key]:
            raise ValueError("Changed " + key)
    if (a["gpu"], b["gpu"]) != (3, 2) or a["render_gpu"] is not None:
        raise ValueError("Unexpected placement")
    before, x = measurements(prior, left, limit)
    after, y = measurements(current, right, limit)
    diff = {k: [i for i in range(limit) if left[i][k] != right[i][k]] for k in ("pre", "action")}
    return dict(steps=limit, different_observation_steps=diff["pre"], different_action_steps=diff["action"],
                reviews_equal=x == y, old=before, new=after, time=time.time(),
                audit_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                note="Technical replay comparison only. Different times, server load and service leases confound timing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "current", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    summary = compare(args.prior, args.current, args.limit)
    with args.destination.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary))
