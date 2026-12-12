"""Check the measured passive arm against older untouched native actions through the first changed input."""
import argparse
import json
from pathlib import Path

from paired_audit import draws_by_step
from source_pair import digest, save


def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def compare(fresh, old):
    read = lambda p: json.loads(p.read_text())
    if read(old / "launch.json")["arm"] != "baseline":
        raise ValueError("Historical reference was not a source navigation run")
    if read(fresh / "selected_live.json") != read(old / "selected_live.json"):
        raise ValueError("Native training goal or start differs")
    for key in ("policy_sha256", "runtime", "source_manifest", "step_budget", "gpu", "render_gpu"):
        if read(fresh / "launch.json")[key] != read(old / "launch.json")[key]:
            raise ValueError("Incompatible source reference " + key)
    a, b = [rows(p / "prefix.jsonl") for p in (fresh, old)]
    qa, qb = [draws_by_step(rows(p / "draws.jsonl")) for p in (fresh, old)]
    common = 0
    for t, (x, y) in enumerate(zip(a, b)):
        if x["pre"] != y["pre"]:
            reason = "different_observation"
            break
        if qa.get(t, []) != qb.get(t, []):
            reason = "different_review_request_or_response"
            break
        if x["action"] != y["action"]:
            reason = "different_action_with_same_logged_inputs"
            break
        common += 1
    else:
        reason = "common_terminal" if len(a) == len(b) else "different_trajectory_length"
    return dict(old=str(old), fresh=str(fresh), common_actions=common, boundary=reason,
                fresh_actions=len(a), old_actions=len(b),
                old_prefix_sha=digest(old / "prefix.jsonl"), fresh_prefix_sha=digest(fresh / "prefix.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("older", nargs="+", type=Path)
    a = parser.parse_args()
    save(a.out, dict(scope="Instrumented passive-vs-source check on the first training row. "
                           "Old single-arm returns are excluded from the four fresh pairs.",
                     comparisons=[compare(a.fresh, p) for p in a.older]))
