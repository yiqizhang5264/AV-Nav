"""Read each registered P0-2 pair once and separate latency by physical device."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from report_surface_pilot import assess, digest, lines, read


def status(run):
    protocol, move = (read(run / k) for k in ("protocol.json", "transfer.json"))
    if (digest(run / "registration.json") != protocol["registry_sha"]
            or digest(run / "transfer.json") != protocol["transfer_sha"]
            or digest(run / "service_identity.json") != move["services_sha"]):
        raise ValueError("Modified registration, hardware manifest or services")
    entries = read(run / "registration.json")["rows"]
    if [r["offset"] for r in entries] != list(range(16)) or len({r["uid"] for r in entries}) != 16:
        raise ValueError("Expected 16 unique registered episodes")
    rows = []
    hardware = {}
    for entry in entries:
        i = entry["offset"]
        inherited = i in move["inherited_offsets"]
        gpu = 3 if inherited else 2
        rev = move["original_commit"] if inherited else protocol["commit"]
        folder = run / f"{i:03d}"
        check = folder / "comparison.json"
        data = dict(uid=entry["uid"], offset=i, category=entry["category"], gpu=gpu)
        if inherited and digest(check) != move["inherited_pair_hashes"][str(i)]:
            raise ValueError("Inherited comparison changed")
        if not check.exists():
            rows.append(dict(**data, status="pending", terminal_arms=len(list(folder.glob("*/attempt_*/record.json")))))
            continue
        saved = read(check)
        if saved["uid"] != entry["uid"]:
            raise ValueError("Registration mismatch")
        pair = assess(check)
        rows.append(dict(**data, **pair))
        if pair["status"] != "bound":
            continue
        for side, key in (("control", "baseline"), ("candidate", "candidate")):
            path = Path(saved[side])
            launch = read(path.parent / "launch.json")
            record = read(path)
            if (launch["gpu"] != gpu or launch["render_gpu"] is not None or launch["commit"] != rev
                    or record["row_sha256"] != entry["row_sha256"] or record["uid"] != entry["uid"]):
                raise ValueError("Mismatched worker at " + str(path))
            calls = lines(path.parent / "pilot_qwen_draws.jsonl")
            fresh = [q["elapsed_s"] for q in calls if not q["reused"]]
            pair[key].update(uncached_review_s=fresh, runtime_s=record["runtime_s"])
            h = hardware.setdefault(gpu, dict(arms=0, cached=0, fresh_s=[], policy_s=[]))
            h["arms"] += 1
            h["cached"] += len(calls) - len(fresh)
            h["fresh_s"].extend(fresh)
            h["policy_s"].extend(q["elapsed_s"] for q in lines(path.parent / "prefix.jsonl"))
    for item in hardware.values():
        for field in ("policy_s", "fresh_s"):
            values = item.pop(field)
            item[field] = dict(count=len(values), median=median(values) if values else None)
    valid = [q for q in rows if q["status"] == "bound"]
    totals = dict(registered=len(rows), pair_status=Counter(r["status"] for r in rows),
                  recovered=sum(q["candidate"]["success"] > q["baseline"]["success"] for q in valid),
                  regressed=sum(q["candidate"]["success"] < q["baseline"]["success"] for q in valid),
                  changed=sum(bool(q["changed_actions"]) for q in valid),
                  zero_trigger=sum(not q["triggers"] for q in valid))
    return dict(totals=totals, timing_bound_only=hardware, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    result = status(args.run)
    with args.destination.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result["totals"]))
