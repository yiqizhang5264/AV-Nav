"""Score a frozen, prefix-only gate against previously executed first-revocation branches."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


def load_rows(path, kind, key):
    opener = gzip.open if path.suffix == ".gz" else open
    rows = {}
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        records = csv.DictReader(source) if kind == "csv" else (json.loads(line) for line in source)
        for row in records:
            uid = row[key]
            if not uid or uid in rows:
                raise ValueError(f"Missing or duplicate {key} in {path}: {uid!r}")
            rows[uid] = row
    return rows


def check_outcome(uid, row):
    if row["success"] not in (0, 1) or not 0 <= row["spl"] <= 1:
        raise ValueError(f"Invalid outcome for {uid}")
    if row["steps"] < 1 or not math.isfinite(row["path_m"]) or row["path_m"] < 0:
        raise ValueError(f"Invalid path or length for {uid}")


def compare(branches, uids, source, dest):
    """Transitions and signed costs, always destination minus source."""
    recovered, regressed = [], []
    successes, failures = 0, 0
    spl_delta, path_delta, step_delta = [], [], 0
    for uid in sorted(uids):
        a = branches[uid][source]
        b = branches[uid][dest]
        if a["success"] == b["success"]:
            successes += int(a["success"])
            failures += 1 - int(a["success"])
        elif b["success"]:
            recovered.append(uid)
        else:
            regressed.append(uid)
        spl_delta.append(b["spl"] - a["spl"])
        path_delta.append(b["path_m"] - a["path_m"])
        step_delta += b["steps"] - a["steps"]
    return dict(n=len(uids), kept_success=successes, kept_failure=failures,
                recovered=len(recovered), regressed=len(regressed),
                recovered_uids=recovered, regressed_uids=regressed,
                net=len(recovered) - len(regressed), sum_delta_spl=math.fsum(spl_delta),
                sum_delta_path_m=math.fsum(path_delta), sum_delta_steps=step_delta)


def summarize(cohort, master, branches, eligible):
    events = cohort.intersection(branches)
    chosen = events.intersection(eligible)
    paired = compare(branches, chosen, "original", "servo")
    initial = sum(master[uid]["success"] for uid in cohort)
    total_spl = math.fsum(master[uid]["spl"] for uid in cohort)
    n = len(cohort)
    return dict(n=n, registered=len(events), eligible=len(chosen),
                baseline_success=initial, gate_success=initial + paired["net"],
                baseline_sr=initial / n, gate_sr=(initial + paired["net"]) / n,
                delta_sr_pp=100 * paired["net"] / n,
                baseline_mean_spl=total_spl / n,
                gate_mean_spl=(total_spl + paired["sum_delta_spl"]) / n,
                delta_mean_spl=paired["sum_delta_spl"] / n,
                selected_servo_vs_original=paired,
                selected_servo_vs_stop=compare(branches, chosen, "stop", "servo"),
                selected_stop_vs_original=compare(branches, chosen, "original", "stop"))


def score(features, records, index):
    if len(index) != 2000 or len(features) != 89 or features.keys() != records.keys():
        raise ValueError("Expected 2000 unique master rows and 89 matching unique feature/branch rows")
    master, branches, eligible = {}, {}, set()
    for uid, row in index.items():
        metrics = json.loads(row["metrics_json"])
        check = int(row["success"])
        if check not in (0, 1) or check != metrics["success"] or not 0 <= metrics["spl"] <= 1:
            raise ValueError(f"Master metrics mismatch for {uid}")
        master[uid] = dict(scene=row["scene_id"], success=check, spl=metrics["spl"])
    for uid, f in features.items():
        b = records[uid]
        progress, drift = f["progress_m"], f["max_aim_drift_m"]
        measurable = progress is not None and drift is not None
        if measurable and (not math.isfinite(progress) or not math.isfinite(drift) or drift < 0):
            raise ValueError(f"Invalid causal features for {uid}")
        if f["t"] != b["t"] or f["eligible"] is not bool(measurable and progress > .1 and drift <= .2):
            raise ValueError(f"First-revocation step or frozen gate mismatch for {uid}")
        r = dict(original=b["original"], stop=b["controls"]["immediate_stop"],
                 servo=b["controls"]["former_aim_servo"])
        for arm in r.values():
            check_outcome(uid, arm)
        if r["original"]["success"] != master[uid]["success"] or not math.isclose(
                r["original"]["spl"], master[uid]["spl"], abs_tol=1e-5):
            raise ValueError(f"Branch baseline outcome mismatch for {uid}")
        branches[uid] = r
        if f["eligible"]:
            eligible.add(uid)
    all_uids = set(master)
    discovery_uid = "bxsVRursffK:81"
    discovery_scene = master[discovery_uid]["scene"]
    by_scene = {}
    for uid, row in master.items():
        by_scene.setdefault(row["scene"], set()).add(uid)
    unique = {u for u, b in branches.items() if b["servo"]["success"] > b["stop"]["success"]}
    return dict(
        scope="First registered event only; unselected episodes retain their original trajectory. "
              "SR is a fraction, delta_sr_pp is in percentage points. The servo branch forces STOP.",
        all=summarize(all_uids, master, branches, eligible),
        exclude_discovery_episode=summarize(all_uids - {discovery_uid}, master, branches, eligible),
        exclude_discovery_scene=summarize(all_uids - by_scene[discovery_scene], master, branches, eligible),
        per_scene={s: summarize(us, master, branches, eligible) for s, us in sorted(by_scene.items())},
        all_registered_servo_vs_stop=compare(branches, branches, "stop", "servo"),
        unique_servo_vs_stop_by_gate=dict(
            eligible_and_unique=sorted(eligible & unique), ineligible_and_unique=sorted(unique - eligible),
            eligible_not_unique=len(eligible - unique), ineligible_not_unique=len(set(branches) - eligible - unique)),
        eligible_uids=sorted(eligible))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "branches", "master", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = score(load_rows(args.features, "jsonl", "uid"), load_rows(args.branches, "jsonl", "uid"),
                   load_rows(args.master, "csv", "episode_uid"))
    result["input_sha256"] = {k: hashlib.sha256(p.read_bytes()).hexdigest()
                              for k, p in vars(args).items() if k != "out"}
    result["score_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.out.open("x", encoding="utf-8") as dst:
        json.dump(result, dst, indent=2, allow_nan=False)
        dst.write("\n")


if __name__ == "__main__":
    main()
