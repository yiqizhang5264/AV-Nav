"""Submit an already registered natural pair to the existing per-pair GPU lease."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time


def run(args):
    protocol = json.loads((args.out / "protocol.json").read_text())
    commit = subprocess.check_output(["git", "-C", str(args.actor), "rev-parse", "HEAD"], text=True).strip()
    if commit != protocol["commit"]:
        raise ValueError("Auxiliary submission must run the frozen actor and scorer")
    sys.path.insert(0, str(args.actor / "research/chapter4"))
    from run_online_surface_pilot import ACTIVE, CONTROL, check_row, digest, read, report_pair, run_natural

    if digest(args.out / "registration.json") != protocol["registry_sha"]:
        raise ValueError("Registration changed")
    members = read(args.out / "registration.json")["rows"]
    index, row = next((i, x) for i, x in enumerate(members) if x["offset"] == args.offset)
    split = check_row(row)
    if split != "train" or protocol["arm"] != ACTIVE or protocol["reference"] != CONTROL:
        raise ValueError("Incompatible registration")
    arms = (ACTIVE, CONTROL) if index % 2 == 0 else (CONTROL, ACTIVE)
    artifacts = {}
    while len(artifacts) < len(arms):
        print("QUEUE_PAIR", row["uid"], flush=True)
        with (args.services / ".ch4_policy_gpu3.lock").open("a") as slot:
            fcntl.flock(slot, fcntl.LOCK_EX)
            for arm in arms:
                record = run_natural(args, row, arm, split)
                if record is None:
                    break
                artifacts[arm] = record
        if len(artifacts) < len(arms):
            time.sleep(15)
    try:
        result = report_pair(artifacts[CONTROL], artifacts[ACTIVE])
    except ValueError as exc:
        result = dict(status="unbound", reason=str(exc), uid=row["uid"],
                      control=str(artifacts[CONTROL]), candidate=str(artifacts[ACTIVE]))
    # The original supervisor remains the sole writer of canonical comparison.json.
    output = args.out / "direct_pair_receipts" / f"{args.offset:03d}.json"
    if output.exists():
        if read(output) != result:
            raise ValueError("An earlier receipt differs")
    else:
        with output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
    print("PAIR_RECEIPT", row["uid"], result["status"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("actor", "services", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("offset", type=int, choices=[4, 8, 12])
    run(p.parse_args())
