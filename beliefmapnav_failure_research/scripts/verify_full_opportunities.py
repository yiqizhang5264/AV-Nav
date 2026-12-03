"""Compare decision opportunities against the master, historical screen and earlier native probes."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


def load_unique(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src) if path.suffix == ".csv" else
                    (json.loads(line) for line in src if line.strip()))
    by_uid = {r["episode_uid"]: r for r in rows}
    if len(rows) != len(by_uid):
        raise ValueError(f"Duplicate episode_uid in {path}")
    return by_uid


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(a, b, tol=1e-8):
    return (isinstance(a, (float, int)) and isinstance(b, (float, int))
            and math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol)


def decision_mask(n, intervals):
    """Expand inclusive decision intervals, requiring sorted, non-adjacent, maximal runs."""
    if type(n) is not int or n <= 0 or not isinstance(intervals, list):
        raise ValueError("Invalid decision count or intervals")
    eligible = [False] * n
    last_end = -2
    for item in intervals:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"Invalid interval {item}")
        start, end = item
        if (type(start) is not int or type(end) is not int or not 0 <= start <= end < n
                or start <= last_end + 1):
            raise ValueError(f"Invalid, overlapping, adjacent or unsorted interval {item}")
        for step in range(start, end + 1):
            eligible[step] = True
        last_end = end
    return eligible


def trace_decisions(trace, n, radius):
    if not isinstance(trace, list) or len(trace) != n + 1:
        raise ValueError("Expected N+1 cached distances for N issued actions")
    if any(type(x) not in (float, int) or not math.isfinite(x) or x < 0 for x in trace):
        raise ValueError("Aligned trajectory contains a missing, nonnumeric, negative or nonfinite distance")
    return [d < radius for d in trace[:-1]]


def expected_fields(eligible, stop, post_inside):
    n = len(eligible)
    indices = [i for i, inside in enumerate(eligible) if inside]
    entries = sum(inside and (i == 0 or not eligible[i - 1]) for i, inside in enumerate(eligible))
    lengths, run = [], 0
    for inside in eligible:
        if inside:
            run += 1
        elif run:
            lengths.append(run)
            run = 0
    lengths.append(run)
    last_inside = eligible[n - 1]
    prefix = "inside" if last_inside else "outside"
    suffix = "inside" if post_inside else "outside"
    return dict(ever_inside=bool(indices), first_step=indices[0] if indices else None,
                last_step=indices[-1] if indices else None, total_inside=len(indices),
                window_count=entries, return_count=max(0, entries - 1), longest_window=max(lengths),
                terminal_suffix=run, stopped_inside=stop and last_inside, final_pre_inside=last_inside,
                final_post_inside=post_inside, final_transition=f"{prefix}_to_{suffix}",
                stop_opportunity_ordinal=len(indices) if last_inside and stop else None,
                stop_window_ordinal=entries if last_inside and stop else None)


def path_efficiency(start_distance, post_distance, path_length, success):
    if not all(math.isfinite(x) and x >= 0 for x in (start_distance, post_distance, path_length)) or not start_distance:
        raise ValueError("Unable to reconstruct path-normalized metrics")
    multiplier = start_distance / max(start_distance, path_length)
    return {"spl": float(success) * multiplier, "soft_spl": max(0.0, 1.0 - post_distance/start_distance) * multiplier}


def compare(index, result, screen, tails, geo_sets, selection, radius, tol, historical_refs=()):
    findings, status_counts, masks = [], Counter(), {}
    inaccessible = Counter()
    coverage = {}
    compared_decisions = 0
    efficiency = {name: dict(compared=0, informative_about_route_length=0, max_absolute_error=None, max_error_uid=None)
                  for name in ("spl", "soft_spl")}
    historical_tolerance = 1e-5
    historical_checks, corroborated, legacy = [], set(), []

    def check(ok, uid, source, field, expected=None, observed=None):
        if not ok:
            findings.append(dict(uid=uid, source=source, field=field, expected=expected, observed=observed))

    def exact(uid, source, field, expected, observed):
        check(expected == observed, uid, source, field, expected, observed)

    for source, expected, observed in (("master_subset", selection, selection & index.keys()),
                                       ("historical_screen", set(index), set(screen)),
                                       ("full_replay", selection, set(result))):
        for uid in sorted(expected - observed):
            check(False, uid, source, "missing")
        for uid in sorted(observed - expected):
            check(False, uid, source, "unexpected")

    known_tails = set()
    for uid in sorted(selection & index.keys() & screen.keys()):
        ref, s = index[uid], screen[uid]
        m = json.loads(ref["metrics_json"])
        n, success, last_action = int(ref["action_print_count"]), int(ref["success"]), int(s["final_action"])
        post = float(m["distance_to_goal"])
        pre = post + float(m["distance_to_goal_reward"])
        exact(uid, "screen", "success", success, int(s["success"]))
        exact(uid, "screen", "actions", n, int(s["actions"]))
        exact(uid, "screen", "stdout_locator", (ref["stdout_path"], int(ref["stdout_stats_line"])),
              (s["stdout_path"], int(s["stats_line"])))
        check(close(post, float(s["terminal_env_distance_m"])), uid, "screen", "terminal_distance",
              post, s["terminal_env_distance_m"])
        exact(uid, "historical_protocol", "success_from_final_action_and_distance", bool(success),
              last_action == 0 and post < radius)
        if success == 0 and last_action != 0 and pre < radius:
            known_tails.add(uid)
        if uid not in result:
            continue
        r = result[uid]
        source = "replay"
        status = r.get("status")
        status_counts[status] += 1
        for field, value in (("success", success), ("scene_id", ref["scene_id"]),
                             ("target_category", ref["target_category"]), ("action_count", n)):
            exact(uid, source, field, value, r.get(field))
        check(status in ("aligned", "unaligned", "unknown_distance", "probe_failed"), uid, source, "status", None, status)
        if status != "aligned":
            exact(uid, source, "opportunities", None, r.get("opportunities"))
            continue
        for field, value in (("final_action", last_action), ("logged_pre_m", pre), ("logged_post_m", post),
                             ("radius_m", radius), ("logged_traveled_stairs", m["traveled_stairs"]),
                             ("replay_traveled_stairs", bool(m["traveled_stairs"]))):
            good = close(r.get(field), value)
            check(good, uid, source, field, value, r.get(field))
        for field, value in (("replay_pre_m", pre), ("replay_post_m", post)):
            check(close(r.get(field), value, tol), uid, source, field, value, r.get(field))
        if r.get("replay_path_length_m") is not None:
            try:
                start, route = r["replay_start_distance_m"], r["replay_path_length_m"]
                values = path_efficiency(start, r["replay_post_m"], route, success)
                for name, value in values.items():
                    if name not in m:
                        continue
                    delta = abs(value - m[name])
                    stats = efficiency[name]
                    stats["compared"] += 1
                    stats["informative_about_route_length"] += value > 0 and route > start
                    if stats["max_absolute_error"] is None or delta > stats["max_absolute_error"]:
                        stats.update(max_absolute_error=delta, max_error_uid=uid)
                    check(close(value, m[name], 1e-5), uid, "historical_path_efficiency", name, m[name], value)
            except (TypeError, ValueError) as exc:
                check(False, uid, source, "path_efficiency", None, str(exc))
        try:
            o = r["opportunities"]
            trace = r["cached_distance_trace_m"]
            mask = trace_decisions(trace, n, radius)
            reported = decision_mask(n, o["intervals"])
            disagreements = [t for t, (actual, claimed) in enumerate(zip(mask, reported)) if actual != claimed]
            check(not disagreements, uid, source, "interval_membership_vs_distance_trace", [], disagreements)
            masks[uid] = mask
            compared_decisions += n
            for value, field in ((trace[0], "replay_start_distance_m"), (trace[-2], "replay_pre_m"),
                                 (trace[-1], "replay_post_m")):
                exact(uid, source, field + "_vs_distance_trace", value, r.get(field))
            minimum = min(trace[:-1])
            exact(uid, source, "min_pre_m", minimum, o.get("min_pre_m"))
            exact(uid, source, "min_pre_step", trace[:-1].index(minimum), o.get("min_pre_step"))
            exact(uid, source, "first_replay_state_inside", r["replay_start_distance_m"] < radius, mask[0])
            exact(uid, source, "last_replay_state_inside", r["replay_pre_m"] < radius, mask[-1])
            exact(uid, "historical_protocol", "last_pre_inside", pre < radius, mask[-1])
            exact(uid, "historical_protocol", "last_post_inside", post < radius, o["final_post_inside"])
            expected = expected_fields(mask, last_action == 0, r["replay_post_m"] < radius)
            for field, value in expected.items():
                check(field in o and value == o[field], uid, source, field, value, o.get(field))
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            check(False, uid, source, "decode_intervals", None, str(exc))

    for source, ref in historical_refs:
        uid = ref["uid"]
        check(uid in masks, uid, source, "historical_reference_has_aligned_replay")
        if uid not in masks:
            continue
        r = result[uid]
        states = r["cached_distance_trace_m"]
        truth = ref["distance_traces_m"]["historical_source"]
        truth_mask = trace_decisions(truth, r["action_count"], radius)
        exact(uid, source, "historical_state_count", len(truth), ref["state_count"])
        deltas = [abs(a-b) for a, b in zip(states, truth)]
        bad = [k for k, delta in enumerate(deltas) if delta > historical_tolerance]
        class_diff = [k for k, (a, b) in enumerate(zip(masks[uid], truth_mask)) if a != b]
        post_matches = (states[-1] < radius) == (truth[-1] < radius)
        check(not bad, uid, source, "state_distance_m", [], bad)
        check(not class_diff, uid, source, "decision_opportunity_membership", [], class_diff)
        check(post_matches, uid, source, "post_state_inside", truth[-1] < radius, states[-1] < radius)
        passed = not bad and not class_diff and post_matches and len(truth) == ref["state_count"]
        if passed:
            corroborated.add(uid)
        historical_checks.append(dict(episode_uid=uid, source=source, states=len(states), decisions=len(truth_mask),
                                      max_abs_error_m=max(deltas), max_error_state=deltas.index(max(deltas)),
                                      state_errors=len(bad), decision_class_disagreements=len(class_diff),
                                      terminal_class_agrees=post_matches, passed=passed,
                                      reference_source_sha256=ref["source_sha256"]))

    def legacy_value(uid, source, field, old, measured, state, threshold):
        if old is not None:
            exact(uid, source, field + "_inside_protocol_radius", old < radius, measured < radius)
        if not close(old, measured, threshold):
            certified = uid in corroborated
            legacy.append(dict(episode_uid=uid, source=source, field=field, state=state,
                               auxiliary_distance_m=old, replay_distance_m=measured, tolerance_m=threshold,
                               installed_reference_corroborates_full_trace=certified))
            if not certified:
                check(False, uid, source, field + "_requires_historical_investigation", old, measured)

    for uid in sorted(known_tails ^ (selection & tails.keys())):
        check(False, uid, "prior_tail", "selected_last_pre_inside_failure", uid in known_tails, uid in tails)
    for source, rows in [("prior_tail", tails), *geo_sets]:
        ids = sorted(selection & rows.keys())
        coverage[source] = dict(available=len(rows), in_scope=len(ids), replay_aligned=sum(u in masks for u in ids))
        for uid in ids:
            if uid not in masks:
                inaccessible[source] += 1
                continue
            mask, prior, r = masks[uid], rows[uid], result[uid]
            trace = r["cached_distance_trace_m"]
            fields = ("action_count", "actions_sha256")
            for field in fields:
                exact(uid, source, field, prior.get(field), r.get(field))
            if source == "prior_tail":
                exact(uid, source, "alignment", "endpoint_checks_passed", prior.get("status"))
                window = prior["window"]
                actual = r["opportunities"]["terminal_suffix"]
                exact(uid, source, "suffix_length", window["suffix_length"], actual)
                steps = [s["policy_step"] for s in window["replay_suffix"]]
                exact(uid, source, "eligible_suffix_steps", steps, list(range(len(mask)-actual, len(mask))))
                boundary = window["preceding_step"]
                checked = window["replay_suffix"] + ([boundary] if boundary is not None else [])
                for item in checked:
                    t = item["policy_step"]
                    for j, name in ((t, "replay_pre_distance_m"), (t + 1, "replay_post_distance_m")):
                        legacy_value(uid, source, f"{name}_step_{t}", item[name], trace[j], j, 1e-8)
                for step, field, old in ((len(mask)-1, "replay_pre_m", "replay_final_pre_distance_m"),
                                         (len(mask), "replay_post_m", "replay_final_post_distance_m")):
                    legacy_value(uid, source, field, prior[old], r[field], step, 1e-8)
            else:
                exact(uid, source, "alignment", "endpoint_checks_passed", prior.get("alignment"))
                for step, field, old in ((0, "replay_start_distance_m", "start_geometry_viewpoint_distance_m"),
                                         (len(mask)-1, "replay_pre_m", "estimated_pre_distance_m"),
                                         (len(mask), "replay_post_m", "estimated_post_distance_m")):
                    legacy_value(uid, source, field, prior[old], r[field], step, tol)
                center = prior["center_step"]
                d = prior["center_estimated_distance_m"]
                if d is not None:
                    legacy_value(uid, source, "center_distance", d, trace[center], center, tol)
                old_within_m = set(prior["geometry_estimate_pre_action_steps_within_1m"])
                differing = [i for i, measured in enumerate(trace[:-1]) if (measured <= 1) != (i in old_within_m)]
                check(not differing, uid, source, "all_pre_steps_vs_prior_1m", [], differing)

    return dict(replay_status_counts=dict(status_counts), selected=len(selection), original_final_pre_failures=len(known_tails),
                decisions_compared_to_trace=compared_decisions,
                installed_historical_reference_checks=historical_checks, installed_reference_tolerance_m=historical_tolerance,
                legacy_distance_discrepancy_count=len(legacy), legacy_distance_discrepancies=legacy,
                historical_path_efficiency=efficiency, path_efficiency_tolerance=1e-5,
                reference_coverage=coverage, unavailable_comparisons=dict(inaccessible),
                discrepancy_count=len(findings), discrepancies=findings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "episodes", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--screen", type=Path, default=Path("diagnostics/screen_02/endpoint_observations.csv"))
    p.add_argument("--tail", type=Path, default=Path("diagnostics/native_stop_tail_02/tail.jsonl"))
    p.add_argument("--native", type=Path, action="append", help="Override the default calibration references")
    p.add_argument("--historical-trace", type=Path, action="append", default=[],
                   help="An audit_distance_refresh.py JSON with distances from installed measurement methods")
    p.add_argument("--radius-m", type=float, default=0.1)
    p.add_argument("--endpoint-tolerance-m", type=float, default=0.01)
    a = p.parse_args()
    native = a.native or [Path("diagnostics") / d / "geometry.jsonl" for d in
                          ("native_motion_01", "independent_motion_01", "stair_geometry_01")]
    index = load_unique(a.index)
    selected = set(load_unique(a.selection)) if a.selection else set(index)
    refs = [(str(path), load_unique(path)) for path in native]
    installed = [(str(path), json.loads(path.read_text(encoding="utf-8"))) for path in a.historical_trace]
    if len(installed) != len({r["uid"] for _, r in installed}):
        p.error("Expected one independent installed-method trace per UID")
    report = compare(index, load_unique(a.episodes), load_unique(a.screen), load_unique(a.tail),
                     refs, selected, a.radius_m, a.endpoint_tolerance_m, installed)
    inputs = [a.index, a.episodes, a.screen, a.tail, *native, *a.historical_trace, Path(__file__)]
    if a.selection:
        inputs.append(a.selection)
    report["input_sha256"] = {str(f): sha256(f) for f in inputs}
    report["radius_m"], report["endpoint_tolerance_m"] = a.radius_m, a.endpoint_tolerance_m
    with a.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("input_sha256", "discrepancies", "legacy_distance_discrepancies")}))
    return int(report["discrepancy_count"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
