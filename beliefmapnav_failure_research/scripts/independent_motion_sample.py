"""Freeze one matched pair per eligible scene outside a specified calibration pilot."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import probe_action_geometry as geometry
from select_decision_pilot import context_key, ordering


def draw(index, prior, seed):
    by_uid = {r["episode_uid"]: r for r in index}
    if not index or not prior or len(by_uid) != len(index):
        raise ValueError("Empty inputs or duplicate indexed episode")
    if len({p["episode_uid"] for p in prior}) != len(prior):
        raise ValueError("Duplicate calibration pilot episode")
    for p in prior:
        if p["scene_id"] != by_uid[p["episode_uid"]]["scene_id"]:
            raise ValueError("Calibration pilot scene disagrees with master index")
    excluded = {r["scene_id"] for r in prior}
    groups = defaultdict(list)
    for row in index:
        if row["scene_id"] not in excluded:
            if row["success"] not in ("0", "1") or not math.isfinite(float(row["initial_geodesic_distance"])):
                raise ValueError("Unexpected outcome or missing matching distance")
            groups[row["scene_id"]].append(row)

    pairs, flow = [], []
    for scene, rows in sorted(groups.items()):
        failures = [r for r in rows if r["success"] == "0"]
        controls = defaultdict(list)
        for r in rows:
            if r["success"] == "1":
                controls[context_key(r)].append(r)
        eligible = [r for r in failures if context_key(r) in controls]
        diagnostics = dict(scene_id=scene, failures=len(failures), successes=len(rows)-len(failures),
                           failures_with_matching_success=len(eligible), matched=False)
        flow.append(diagnostics)
        if not eligible:
            continue
        failure = min(eligible, key=lambda r: ordering(seed, scene, r["episode_uid"]))
        options = controls[context_key(failure)]
        def gap(r):
            return abs(float(r["initial_geodesic_distance"]) - float(failure["initial_geodesic_distance"]))
        success = min(options, key=lambda r: (gap(r), ordering(seed, failure["episode_uid"], r["episode_uid"])))
        pairs.append((failure, success, gap(success)))
        diagnostics.update(matched=True, failure_uid=failure["episode_uid"], success_uid=success["episode_uid"],
                           chosen_target=failure["target_category"], selected_attempt_stdout=failure["stdout_path"],
                           eligible_successes_for_chosen_failure=len(options), closest_distance_gap_m=gap(success))
    return sorted(excluded), flow, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "prior_pilot", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--report-gap-m", type=float, default=1.,
                        help="Descriptive threshold only; pairs are retained regardless of gap")
    a = parser.parse_args()
    if not math.isfinite(a.report_gap_m) or a.report_gap_m < 0:
        parser.error("Expected a finite, nonnegative descriptive gap threshold")
    index, prior = geometry.read_csv(a.index), geometry.read_csv(a.prior_pilot)
    excluded, flow, pairs = draw(index, prior, a.seed)
    gaps = [gap for _, _, gap in pairs]
    pair_ids = [[f["episode_uid"], s["episode_uid"]] for f, s, _ in pairs]
    lock_data = json.dumps(pair_ids, separators=(",", ":"), ensure_ascii=True)
    design = dict(seed=a.seed, excluded_pilot_scenes=excluded, nonpilot_scenes=len(flow),
                  matched_scenes=len(pairs), skipped_scenes=[r["scene_id"] for r in flow if not r["matched"]],
                  pair_ids_sha256=hashlib.sha256(lock_data.encode()).hexdigest(), ordered_pair_ids=pair_ids,
                  scene_selection=flow, matching_keys=["scene_id", "target_category", "stdout_path"],
                  sampling="Seeded SHA-256 rank within failures with >=1 success in matching context; "
                           "nearest initial geodesic success, with seeded tie break. No gap cutoff.",
                  purpose="Technical out-of-pilot-scene replay check; no held-out policy efficacy or failure prevalence estimate.",
                  input_sha256={str(p): geometry.checksum(p) for p in (a.index, a.prior_pilot, Path(__file__))},
                  gap_median_m=statistics.median(gaps) if gaps else None, gap_max_m=max(gaps, default=None),
                  report_gap_m=a.report_gap_m, gaps_above_report_threshold=sum(v > a.report_gap_m for v in gaps))
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    records = []
    for failure, success, gap in pairs:
        for row, other in ((failure, success), (success, failure)):
            actions = geometry.read_actions(row)
            metrics = json.loads(row["metrics_json"])
            post = float(metrics["distance_to_goal"])
            pre = post + float(metrics["distance_to_goal_reward"])
            if not math.isfinite(pre) or not math.isfinite(post):
                raise ValueError(f"Nonfinite historical endpoint in frozen selection: {row['episode_uid']}")
            last = len(actions)-1
            records.append(dict(slot=row["scene_id"], side="failure" if row is failure else "success",
                                episode_uid=row["episode_uid"], scene_id=row["scene_id"], target_category=row["target_category"],
                                comparison_uid=other["episode_uid"], start_distance_m=float(row["initial_geodesic_distance"]),
                                abs_pair_distance_gap_m=gap, stdout_path=row["stdout_path"], stdout_start_line=row["stdout_start_line"],
                                stdout_stats_line=row["stdout_stats_line"], center_step=last, first_window_step=max(0, last-5),
                                last_window_step=last, policy_actions=len(actions), final_action=actions[-1],
                                last_pre_env_distance_m=pre, terminal_env_distance_m=post, original_image_dir=row["image_dir"]))
    if records:
        with (a.out / "pilot.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(dict(nonpilot_scenes=len(flow), pairs=len(pairs), episodes=len(records),
                          gap_max_m=design["gap_max_m"], pair_ids_sha256=design["pair_ids_sha256"])))


if __name__ == "__main__":
    main()
