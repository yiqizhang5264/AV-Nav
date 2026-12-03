"""Compare the first eligible decision mode in baseline failures and matched baseline successes."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from build_episode_index import checksum
from summarize_full_opportunities import keyed, read_csv, read_jsonl


def eligible_decisions(master, replay):
    index, measured = keyed(master), keyed(replay)
    if not index or index.keys() != measured.keys():
        raise ValueError("Expected identical indexed and replayed episode sets")
    decisions, eligibility = [], {0:Counter(), 1:Counter()}
    for uid, source in index.items():
        r = measured[uid]
        outcome = int(source["success"])
        if (outcome not in (0, 1) or r["success"] != outcome
                or any(r[k] != source[k] for k in ("scene_id", "target_category", "stdout_path"))
                or not all(source[k] for k in ("scene_id", "target_category", "stdout_path"))):
            raise ValueError(f"Original identity differs from replay for {uid}")
        op = r["opportunities"]
        if r["status"] != "aligned":
            if op is not None:
                raise ValueError(f"Unaudited intervals for {uid}")
            eligibility[outcome]["unknown"] += 1
            continue
        if bool(op["intervals"]) != op["ever_inside"] or len(op["boundaries"]) != len(op["intervals"]):
            raise ValueError(f"Invalid eligible interval or boundary count for {uid}")
        if not op["ever_inside"]:
            eligibility[outcome]["never"] += 1
            continue
        mode = op["boundaries"][0]["first_mode"]
        start = Decimal(source["initial_geodesic_distance"])
        if (not isinstance(mode,str) or not mode or op["first_step"] != op["intervals"][0][0]
                or not start.is_finite() or start < 0):
            raise ValueError(f"Missing first-mode evidence or starting distance for {uid}")
        eligibility[outcome]["ever"] += 1
        decisions.append(dict(uid=uid, outcome=outcome, scene_id=source["scene_id"], category=source["target_category"],
                              stdout_path=source["stdout_path"], initial_distance=start, first_mode=mode))
    return decisions, eligibility


def stratum(d):
    return d["scene_id"], d["category"], d["stdout_path"]


def match(decisions):
    controls = defaultdict(list)
    for r in decisions:
        if r["outcome"]:
            controls[stratum(r)].append(r)
    pairs, unmatched = [], []
    for f in sorted((r for r in decisions if not r["outcome"]), key=lambda r:r["uid"]):
        candidates = controls.get(stratum(f), [])
        if not candidates:
            unmatched.append(f)
            continue
        def distance(s):
            return abs(f["initial_distance"] - s["initial_distance"])
        gap = min(map(distance, candidates))
        tied = [s for s in candidates if distance(s) == gap]
        s = min(tied, key=lambda r:r["uid"])
        pairs.append(dict(failure_uid=f["uid"], success_uid=s["uid"], scene_id=f["scene_id"],
                          category=f["category"], stdout_path=f["stdout_path"],
                          failure_initial_m=f["initial_distance"], success_initial_m=s["initial_distance"],
                          gap_m=gap, eligible_success_candidates=len(candidates), exact_minimum_ties=len(tied),
                          failure_mode=f["first_mode"], success_mode=s["first_mode"]))
    return pairs, unmatched


def describe(pairs):
    controls = Counter(r["success_uid"] for r in pairs)
    distances = [float(r["gap_m"]) for r in pairs]
    modes = {}
    for mode in ("navigate","explore"):
        failure_only = sum(r["failure_mode"] == mode and r["success_mode"] != mode for r in pairs)
        success_only = sum(r["failure_mode"] != mode and r["success_mode"] == mode for r in pairs)
        both = sum(r["failure_mode"] == mode and r["success_mode"] == mode for r in pairs)
        modes[mode] = dict(failure=both+failure_only, success_control=both+success_only, both=both,
                           failure_only=failure_only, success_control_only=success_only,
                           neither=len(pairs)-failure_only-success_only-both,
                           difference_failure_minus_control_pp=100*(failure_only-success_only)/len(pairs) if pairs else None)
    return dict(pairs=len(pairs), scenes=len({r["scene_id"] for r in pairs}),
                unique_controls=len(controls), distinct_reused_controls=sum(n > 1 for n in controls.values()),
                selections_beyond_first_use=len(pairs)-len(controls), max_control_uses=max(controls.values(), default=0),
                multiple_nearest_choices=sum(r["exact_minimum_ties"]>1 for r in pairs),
                median_gap_m=statistics.median(distances) if distances else None, max_gap_m=max(distances, default=None),
                failure_mode_counts=Counter(r["failure_mode"] for r in pairs),
                success_control_mode_counts=Counter(r["success_mode"] for r in pairs), paired_contrasts=modes)


def run(master, replay):
    decisions, eligibility = eligible_decisions(master,replay)
    failures = [d for d in decisions if d["outcome"] == 0]
    successes = [d for d in decisions if d["outcome"] == 1]
    failure_strata = {stratum(r) for r in failures}
    success_strata = {stratum(r) for r in successes}
    common = failure_strata & success_strata
    pairs, unmatched = match(decisions)
    close = [r for r in pairs if r["gap_m"] <= Decimal("1")]
    ordered_pairs = [[r["failure_uid"],r["success_uid"]] for r in pairs]
    digest = hashlib.sha256(json.dumps(ordered_pairs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    by_scene = {}
    for name in sorted({r["scene_id"] for r in decisions}):
        scene_pairs = [r for r in pairs if r["scene_id"] == name]
        sub = describe(scene_pairs)
        by_scene[name] = dict(eligible_failures=sum(r["scene_id"]==name for r in failures),
                              eligible_successes=sum(r["scene_id"]==name for r in successes),
                              matched_pairs=len(scene_pairs), unique_controls=sub["unique_controls"],
                              navigate=sub["paired_contrasts"]["navigate"], explore=sub["paired_contrasts"]["explore"])
    summary = dict(eligibility_by_original_success=eligibility, eligible_failures=len(failures), eligible_successes=len(successes),
                   all_eligible_failure_modes=Counter(d["first_mode"] for d in failures),
                   all_eligible_success_modes=Counter(d["first_mode"] for d in successes),
                   failure_strata=len(failure_strata), success_strata=len(success_strata), common_strata=len(common),
                   unmatched_failure_strata=len(failure_strata-common), unmatched_failures_without_eligible_control=len(unmatched),
                   eligible_successes_on_common_support=sum(stratum(r) in common for r in successes),
                   unmatched_failure_mode_counts=Counter(d["first_mode"] for d in unmatched),
                   primary=describe(pairs), sensitivity_gap_at_most_one_m=describe(close), by_scene=by_scene,
                   ordered_pair_uid_sha256=digest,
                   method="Among endpoint-aligned episodes with at least one in-radius pre-action decision, "
                   "exactly match scene, original target category and attempt stdout. Within that stratum match "
                   "each failure to the nearest successful initial geodesic distance with replacement, breaking "
                   "exact distance ties by lexicographic episode UID. Primary uses all supported failures. "
                   "Sensitivity retains matched pairs with initial distance difference <= 1 m. Counts weight each "
                   "matched failure equally. Modes come from the first eligible decision of each original trajectory.",
                   interpretation="Matching conditions on a policy-dependent observed opportunity. Class contrasts "
                   "describe these baseline trajectories. Reused controls and scene clustering limit independence; "
                   "the comparison does not establish intervention effects.")
    return pairs, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "episodes", "out"):
        p.add_argument(key,type=Path)
    p.add_argument("--pairs-csv",type=Path)
    a = p.parse_args()
    if a.out.exists() or (a.pairs_csv and (a.pairs_csv.exists() or a.out.resolve()==a.pairs_csv.resolve())):
        p.error("Expected distinct fresh output paths")
    pairs, summary = run(read_csv(a.index),read_jsonl(a.episodes))
    summary["input_sha256"] = {str(x):checksum(x) for x in (a.index,a.episodes,Path(__file__))}
    if a.pairs_csv:
        columns = list(pairs[0]) if pairs else ["failure_uid","success_uid","gap_m"]
        with a.pairs_csv.open("x",encoding="utf-8",newline="") as stream:
            w = csv.DictWriter(stream,fieldnames=columns)
            w.writeheader()
            w.writerows(pairs)
        summary["pair_csv_sha256"] = checksum(a.pairs_csv)
    with a.out.open("x",encoding="utf-8") as stream:
        json.dump(summary,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(primary_pairs=summary["primary"]["pairs"], close_pairs=summary["sensitivity_gap_at_most_one_m"]["pairs"],
                          unmatched_failures=summary["unmatched_failures_without_eligible_control"])))


if __name__ == "__main__":
    main()
