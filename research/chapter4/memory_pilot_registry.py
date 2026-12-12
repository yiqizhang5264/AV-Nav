"""Register four already ordered training rows for the Chapter 4 natural-endpoint pilot."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path


FIT_SHA = "2813690a333cdbc93eeb73ce3ed3158e1d9ef84d2ceb7d06317b3a20287ad1c3"
OFFSETS = (0, 4, 8, 12)


def sha256(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def validate_row(row):
    shard = Path(row["source"])
    if shard.parent.parent.name != "train" or row["cohort"] != "fit":
        raise ValueError("Only registered training rows may be enrolled")
    if sha256(shard) != row["source_sha256"]:
        raise ValueError(f"Changed source shard for {row['uid']}")
    with gzip.open(shard, "rt", encoding="utf-8") as stream:
        episode = json.load(stream)["episodes"][row["row_index"]]
    row_sha = hashlib.sha256(json.dumps(episode, sort_keys=True).encode()).hexdigest()
    if row_sha != row["row_sha256"]:
        raise ValueError(f"Changed episode content for {row['uid']}")
    if row["uid"] != f"hm3dv1/train/{row['scene']}/{row['row_index']}":
        raise ValueError(f"UID and physical training row disagree: {row['uid']}")


def register(cohorts, out):
    queue = cohorts / "fit.jsonl"
    registry = cohorts / "register.json"
    registered = json.loads(registry.read_text(encoding="utf-8"))
    if sha256(queue) != FIT_SHA or registered["queues"]["fit"]["file_sha256"] != FIT_SHA:
        raise ValueError("Previously registered fit queue changed")
    all_rows = [json.loads(line) for line in queue.read_text(encoding="utf-8").splitlines()]
    rows = []
    for offset in OFFSETS:
        row = all_rows[offset]
        validate_row(row)
        rows.append(dict(row, offset=offset, baseline_record=None))
    if len({row["scene"] for row in rows}) != len(rows):
        raise ValueError("Training rows must span distinct scenes")
    plan = dict(
        schema="chapter4-surface-memory-natural-pilot-v1",
        cohort="fit", cohort_sha256=FIT_SHA, registry_sha256=sha256(registry),
        registration_code_sha256=sha256(Path(__file__)), offsets=list(OFFSETS), rows=rows,
        seed=100, step_budget=500, entry="Habitat episode start, unforced navigation",
        endpoint="Native STOP or the 500-action environment cap; retain zero-trigger runs.",
        selection="First registered row in each of the first four training-scene blocks in fit.jsonl.",
        arms="Fresh passive control and active historical-surface turn, same runner generation and seed.",
        archive_policy="Earlier controls are provenance checks only; no archive record is reused.",
        outcomes=["success", "spl", "action_count", "review_calls", "executed_turns", "runtime_s"],
        interpretation=(
            "Training pilot for feasibility. Check identity and pre-intervention equality before comparing outcomes. "
            "Report recoveries and regressions separately with unchanged and zero-trigger pairs; "
            "four fitted scenes do not estimate generalization. A gain at an intervention-linked, "
            "comparable natural endpoint warrants further independent testing; no changed action is inconclusive."
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if json.loads(out.read_text(encoding="utf-8")) != plan:
            raise ValueError("Registration path already holds a different plan")
        return
    temporary = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.link(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    register_parser = sub.add_parser("register")
    register_parser.add_argument("cohorts", type=Path)
    register_parser.add_argument("out", type=Path)
    args = parser.parse_args()
    register(args.cohorts, args.out)
