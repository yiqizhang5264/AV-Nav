"""Describe protocol-valid pre-action STOP opportunities on the original trajectories."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from build_episode_index import checksum


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def keyed(rows):
    result = {r["episode_uid"]: r for r in rows}
    if len(result) != len(rows) or "" in result:
        raise ValueError("Empty or duplicated episode UID")
    return result


def interval_metrics(intervals, n, stopped, post_inside):
    """Derive decision-indexed visits; a post-terminal state has no action opportunity."""
    previous = -2
    lengths = []
    for first, last in intervals:
        if type(first) is not int or type(last) is not int or not previous+1 < first <= last < n:
            raise ValueError("Invalid, overlapping, adjacent or unsorted inclusive intervals")
        lengths.append(last-first+1)
        previous = last
    visits = len(lengths)
    ever = bool(visits)
    inside = ever and intervals[-1][1] == n-1
    total = sum(lengths)
    first = intervals[0][0] if ever else None
    last = intervals[-1][1] if ever else None
    suffix = lengths[-1] if inside else 0
    stop_inside = stopped and inside
    last_exit_pre = sum(b < n-1 for a, b in intervals)
    final_action_exit = inside and not post_inside
    return dict(ever_inside=ever, first_step=first, last_step=last, total_inside=total,
                window_count=visits, return_count=max(0, visits-1), longest_window=max(lengths, default=0),
                terminal_suffix=suffix, first_window_length=lengths[0] if ever else None,
                stopped_inside=stop_inside, stop_opportunity_ordinal=total if stop_inside else None,
                stop_window_ordinal=visits if stop_inside else None, final_pre_inside=inside,
                final_post_inside=post_inside, exited_before_final_decision=bool(last_exit_pre),
                any_exit_including_final=bool(last_exit_pre or final_action_exit),
                exited_on_final_action=final_action_exit, final_action_entry=not inside and post_inside,
                first_opportunity_to_stop_steps=n-1-first if stop_inside else None)


def episode_record(master, replay, obs, radius):
    uid = master["episode_uid"]
    success = int(master["success"])
    n = int(master["action_print_count"])
    if (int(replay["success"]) != success or replay["scene_id"] != master["scene_id"]
            or replay["target_category"] != master["target_category"] or n != replay["action_count"]
            or replay["stdout_path"] != master["stdout_path"]
            or replay["stdout_start_line"] != int(master["stdout_start_line"])
            or replay["stdout_stats_line"] != int(master["stdout_stats_line"])
            or int(obs["success"]) != success or int(obs["actions"]) != n or n <= 0):
        raise ValueError(f"Episode identity or action count mismatch: {uid}")
    metrics = json.loads(master["metrics_json"])
    post = float(metrics["distance_to_goal"])
    pre = post + float(metrics["distance_to_goal_reward"])
    final = int(obs["final_action"])
    if (not math.isfinite(post) or not math.isfinite(pre) or post != float(obs["terminal_env_distance_m"])
            or obs["stdout_path"] != master["stdout_path"] or int(obs["stats_line"]) != int(master["stdout_stats_line"])
            or (replay.get("final_action") is not None and replay["final_action"] != final)
            or (replay.get("final_mode") is not None and replay["final_mode"] != obs["final_mode"])
            or (replay.get("radius_m") is not None and replay["radius_m"] != radius)
            or bool(success) != (final == 0 and post < radius)):
        raise ValueError(f"Original terminal protocol or evidence locator mismatch: {uid}")
    distance = float(master["initial_geodesic_distance"])
    if not math.isfinite(distance) or distance < 0:
        raise ValueError(f"Invalid starting distance at {uid}")
    version = master["policy_sha256"] if master["policy_sha256_basis"] == "suite_manifest" else master["policy_sha256_inferred"]
    band = "<5" if distance < 5 else ("5_to_<10" if distance < 10 else ">=10")
    row = dict(episode_uid=uid, scene_id=master["scene_id"], target_category=master["target_category"],
               policy_sha256=version or "unknown", policy_sha256_basis=master["policy_sha256_basis"],
               initial_distance_band_m=band, original_failure_label=master["failure_reason"],
               original_success=success, action_count=n, final_action=final, final_mode=obs["final_mode"],
               termination_action="STOP" if final == 0 else "non_STOP",
               logged_final_pre_inside=pre < radius, logged_final_post_inside=post < radius,
               status=replay["status"], trajectory_class="unknown")
    if row["status"] != "aligned":
        if replay.get("opportunities") is not None:
            raise ValueError(f"Unvalidated trajectory exposed opportunities: {uid}")
        return row

    raw = replay["opportunities"]
    derived = interval_metrics(raw["intervals"], n, final == 0, post < radius)
    for name in ("ever_inside", "first_step", "last_step", "total_inside", "window_count", "return_count",
                 "longest_window", "terminal_suffix", "final_pre_inside", "final_post_inside",
                 "stopped_inside", "stop_opportunity_ordinal", "stop_window_ordinal"):
        if raw[name] != derived[name]:
            raise ValueError(f"Interval summary disagrees for {uid}: {name}")
    if derived["final_pre_inside"] != (pre < radius) or derived["stopped_inside"] != bool(success):
        raise ValueError(f"Opportunity interval disagrees with historical terminal evidence: {uid}")
    row.update(derived)
    if not derived["ever_inside"]:
        row["trajectory_class"] = "no_pre_action_opportunity"
    elif not derived["final_pre_inside"]:
        row["trajectory_class"] = "previously_inside_final_pre_outside"
    elif derived["return_count"]:
        row["trajectory_class"] = "returned_final_pre_inside"
    else:
        row["trajectory_class"] = "first_visit_continued_to_final_decision"
    return row


def distribution(values):
    if not values:
        return dict(n=0, min=None, q25=None, median=None, q75=None, max=None)
    seq = sorted(values)
    def quantile(q):
        rank = (len(seq)-1)*q
        return seq[math.floor(rank)] + (seq[math.ceil(rank)]-seq[math.floor(rank)])*(rank-math.floor(rank))
    return dict(n=len(seq), min=seq[0], q25=quantile(.25), median=statistics.median(seq),
                q75=quantile(.75), max=seq[-1])


def group_summary(rows):
    aligned = [r for r in rows if r["status"] == "aligned"]
    unknown = [r for r in rows if r["status"] != "aligned"]
    exposed = [r for r in aligned if r["ever_inside"]]
    terminal_known = sum(r["logged_final_pre_inside"] for r in unknown)
    definitely_ever = len(exposed)+terminal_known
    possibly_ever = len(exposed)+len(unknown)
    return dict(episodes=len(rows), aligned=len(aligned), unknown=len(unknown),
                logged_final_pre_inside=sum(r["logged_final_pre_inside"] for r in rows),
                logged_final_post_inside=sum(r["logged_final_post_inside"] for r in rows),
                unknown_with_logged_terminal_opportunity=terminal_known, ever_pre_inside=len(exposed),
                never_pre_inside=len(aligned)-len(exposed), complete_ever_fraction=len(exposed)/len(aligned) if aligned else None,
                all_ever_lower_count=definitely_ever, all_ever_upper_count=possibly_ever,
                all_ever_lower_fraction=definitely_ever/len(rows), all_ever_upper_fraction=possibly_ever/len(rows),
                any_exit_before_final_decision=sum(r["exited_before_final_decision"] for r in aligned),
                any_exit_including_final_action=sum(r["any_exit_including_final"] for r in aligned),
                visited_then_final_pre_outside=sum(r["ever_inside"] and not r["final_pre_inside"] for r in aligned),
                visited_then_final_post_outside=sum(r["ever_inside"] and not r["final_post_inside"] for r in aligned),
                returned_on_later_decision=sum(r["return_count"] > 0 for r in aligned),
                multiple_returns=sum(r["return_count"] > 1 for r in aligned),
                first_entry_only_after_last_action=sum(not r["ever_inside"] and r["final_post_inside"] for r in aligned),
                exited_on_final_action=sum(r["exited_on_final_action"] for r in aligned),
                success_stops_at_first_opportunity=sum(r["stop_opportunity_ordinal"] == 1 for r in aligned),
                success_stops_at_later_opportunity=sum((r["stop_opportunity_ordinal"] or 0) > 1 for r in aligned),
                total_inside_decisions=sum(r["total_inside"] for r in aligned),
                total_visits=sum(r["window_count"] for r in aligned),
                total_decisions_aligned=sum(r["action_count"] for r in aligned))


def histogram(rows, field):
    return dict(sorted(Counter(r[field] for r in rows if r.get(field) is not None).items()))


def details(rows):
    exposed = [r for r in rows if r["status"] == "aligned" and r["ever_inside"]]
    ordinals = [r["stop_opportunity_ordinal"] for r in exposed if r["stop_opportunity_ordinal"] is not None]
    return dict(**group_summary(rows), status_counts=Counter(r["status"] for r in rows),
                trajectory_classes=Counter(r["trajectory_class"] for r in rows),
                conditional_on_ever={k: distribution([r[k] for r in exposed]) for k in
                    ("first_step", "first_window_length", "total_inside", "longest_window", "window_count")},
                stop_opportunity_ordinal_histogram=histogram(exposed,"stop_opportunity_ordinal"),
                stop_visit_ordinal_histogram=histogram(exposed,"stop_window_ordinal"),
                stop_ordinal_summary=distribution(ordinals),
                stopped_by_opportunity_ordinal={k:sum(v <= k for v in ordinals) for k in (1,2,5,10)},
                success_stops_after_prior_exit=sum(r["stopped_inside"] and r["return_count"]>0 for r in exposed),
                ever_inside_summary_by_terminal_action={
                    s:dict(ever=sum(r["termination_action"] == s for r in exposed),
                           visited_then_final_pre_outside=sum(r["termination_action"] == s and not r["final_pre_inside"] for r in exposed),
                           final_pre_inside=sum(r["termination_action"] == s and r["final_pre_inside"] for r in exposed))
                    for s in ("STOP", "non_STOP")},
                first_inside_to_actual_stop_steps=distribution([r["first_opportunity_to_stop_steps"] for r in exposed
                    if r["first_opportunity_to_stop_steps"] is not None]))


def cross_check(rows, terminal, tails):
    identities = {r["episode_uid"] for r in rows}
    known = {r["episode_uid"] for r in rows if not r["original_success"] and r["logged_final_pre_inside"]}
    if terminal.keys() & identities != known or tails.keys() & identities != known:
        raise ValueError("Historical terminal-case membership disagrees with previous audits")
    checked = 0
    for r in rows:
        uid = r["episode_uid"]
        if uid not in known:
            continue
        if int(terminal[uid]["policy_step"]) != r["action_count"]-1 or int(terminal[uid]["action"]) != r["final_action"]:
            raise ValueError(f"Terminal step or final action differs from previous audit: {uid}")
        if r["status"] == "aligned" and tails[uid]["status"] == "endpoint_checks_passed":
            if r["terminal_suffix"] != tails[uid]["window"]["suffix_length"]:
                raise ValueError(f"Terminal opportunity tail differs from earlier native replay: {uid}")
            checked += 1
    return dict(previous_terminal_failure_membership=len(known), earlier_native_suffix_lengths_compared=checked)


def write_csv(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "episodes", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--terminal-windows", type=Path, required=True)
    p.add_argument("--tail-validation", type=Path, required=True)
    p.add_argument("--selection", type=Path)
    a = p.parse_args()
    master = keyed(read_csv(a.index))
    obs = keyed(read_csv(a.observations))
    replay = keyed(read_jsonl(a.episodes))
    ids = keyed(read_csv(a.selection)).keys() if a.selection else master.keys()
    if not ids or not ids <= master.keys() or obs.keys() != master.keys() or ids != replay.keys():
        raise ValueError("Original observations or completed replay identities disagree with the analysis scope")
    # Threshold was separately validated on all 12 historical configurations.
    terminal_summary_path = a.terminal_windows.with_name("summary.json")
    with terminal_summary_path.open(encoding="utf-8") as f:
        radius = json.load(f)["threshold_m"]
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid audited success radius")
    rows = [episode_record(master[uid], replay[uid], obs[uid], radius) for uid in sorted(ids)]
    cross = cross_check(rows, keyed(read_csv(a.terminal_windows)), keyed(read_jsonl(a.tail_validation)))
    strata = []
    by_outcome = {}
    for flag in (0, 1):
        cohort = [r for r in rows if r["original_success"] == flag]
        if not cohort:
            continue
        by_outcome[flag] = details(cohort)
        for key in ("scene_id", "target_category", "policy_sha256", "initial_distance_band_m", "original_failure_label", "final_mode", "termination_action"):
            for value in sorted({r[key] for r in cohort}):
                subgroup = [r for r in cohort if r[key] == value]
                strata.append(dict(original_success=flag, grouping=key, stratum=value, **group_summary(subgroup)))
    paths = [a.index, a.episodes, a.observations, a.terminal_windows, terminal_summary_path, a.tail_validation,
             Path(__file__)]
    if a.selection:
        paths.append(a.selection)
    summary = dict(selected=len(rows), aligned=sum(r["status"]=="aligned" for r in rows),
                   radius_m=radius, by_original_success=by_outcome, independent_checks=cross,
                   definition="Opportunity at original pre-action state t means Habitat VIEW_POINTS distance < radius. "
                   "Intervals are inclusive. A final post-action entry cannot create another decision. Return means "
                   "a new in-radius decision interval following an out-of-radius decision. STOP opportunity ordinal "
                   "counts all in-radius decisions, starting at one. A position need not be visually identifiable.",
                   scope="Descriptive finite-cohort counts. All-episode bounds credit unknown replays for independently "
                   "observed final opportunities. No closed-loop recovery, policy propensity or population inference.",
                   input_sha256={str(f): checksum(f) for f in paths})
    a.out.mkdir(parents=True, exist_ok=False)
    write_csv(a.out/"episodes.csv", rows)
    write_csv(a.out/"strata.csv", strata)
    (a.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(dict(selected=len(rows), aligned=summary["aligned"], independent_checks=cross)))


if __name__ == "__main__":
    main()
