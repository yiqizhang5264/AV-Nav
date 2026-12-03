"""Produce evidence-linked module observations for each failure and paired entry-window contrasts."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_module_events import csv_rows, flags, keyed
from build_episode_index import checksum


MARKERS = ("detected_candidate_print", "vqa_reject", "normal_marker_without_postcheck", "write_returned",
           "map_post_false", "map_post_true", "goal_invalidation", "map_true_and_explore",
           "map_true_and_stair", "map_true_and_navigate", "stair_frontier_disabled",
           "frontier_cyclic_candidate_skip", "frontier_all_cyclic_fallback", "voxel_warning")
GAPS = {
    "near_stop": "Track the chosen physical instance, its point cloud, height, blacklist history and final stopping pose.",
    "delegated_stop": "Record the exact PointNav target, proposed local action and admissible alternative.",
    "empty_frontier": "Retain raw and filtered frontiers, reachable unexplored areas, floor flags and prior selected routes.",
    "other_stop": "Recover the controller call path and action source.",
    "budget": "Identify where a useful observation or reachable path existed and which module excluded it.",
}


def read_json_rows(path):
    with path.open(encoding="utf-8") as stream:
        return keyed([json.loads(line) for line in stream])


def terminal_module(branch):
    if branch.startswith("navigate_xy_"):
        return "near_stop"
    if branch == "navigate_pointnav_delegated":
        return "delegated_stop"
    if branch in ("frontier_all_floors_empty", "frontier_current_floor_empty"):
        return "empty_frontier"
    return "budget" if branch == "no_STOP" else "other_stop"


def anchor_evidence(window):
    t = window["anchor_step"]
    rows = [r for r in window["rows"] if t-5 <= r["policy_step"] <= t]
    if [r["policy_step"] for r in rows] != list(range(max(0,t-5),t+1)):
        raise ValueError(f"Missing decisions before anchor {window['episode_uid']}")
    hits = {}
    for row in rows:
        for marker in flags(row).intersection(MARKERS):
            # For derived patterns the action line locates the cycle. Preserve the literal
            # inputs as well, so that a reader can distinguish printed and derived evidence.
            source = [[e["event"], e["lf"]] for e in row["events"] if e["event"] == marker]
            if not source:
                source = [[e["event"], e["lf"]] for e in row["events"] if e["event"] != "stair_centroid_post"]
            hits[marker] = dict(step=row["policy_step"], action_lf=row["action_line"], literal=source)
    return len(rows), hits


def paired_summary(pairs, episodes, observations):
    results = {"all_links": {}, "both_full_six_decisions": {}}
    ids = set()
    full = []
    for link in pairs:
        f,s = link["failure_uid"],link["success_uid"]
        if f in ids or not (episodes[f]["success"] == 0 and episodes[s]["success"] == 1):
            raise ValueError("Invalid matched outcome or repeated failure")
        ids.add(f)
        for uid, side in ((f,"failure_mode"),(s,"success_mode")):
            e = episodes[uid]
            if (not e["ever_inside"] or e["anchor_mode"] != link[side] or e["scene_id"] != link["scene_id"]
                    or e["target_category"] != link["category"] or e["stdout_path"] != link["stdout_path"]):
                raise ValueError(f"Pair context drift {uid}")
        if observations[f][0] == observations[s][0] == 6:
            full.append(link)
    for name, links in (("all_links",pairs),("both_full_six_decisions",full)):
        cells = {}
        for marker in MARKERS:
            arr = Counter()
            for r in links:
                f,s = r["failure_uid"],r["success_uid"]
                a,b = marker in observations[f][1], marker in observations[s][1]
                arr[("neither","success_only","failure_only","both")[int(a)*2+int(b)]] += 1
            cells[marker] = dict(arr)
        results[name] = dict(n_links=len(links), unique_controls=len({r["success_uid"] for r in links}), markers=cells)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("events","terminal","pairs","output"):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    paths = [a.events/"episodes.jsonl", a.events/"windows.jsonl", a.terminal, a.pairs]
    episodes,windows = [read_json_rows(f) for f in paths[:2]]
    terminals = keyed(csv_rows(a.terminal))
    if not (episodes.keys()==windows.keys()==terminals.keys()):
        raise ValueError("Cohorts disagree")
    observations,groups,overlays = {},{},[]
    terminal_groups = defaultdict(Counter)
    histories = defaultdict(Counter)
    for uid,e in episodes.items():
        w,r = windows[uid],terminals[uid]
        center = e["anchor_step"]
        if ((w["anchor_step"],int(r["original_success"]),r["stdout_path"],int(r["action_lf"])) !=
                (center,e["success"],e["stdout_path"],w["terminal"]["action_line"])):
            raise ValueError(f"Episode evidence disagrees at {uid}")
        width, hits = observations[uid] = anchor_evidence(w)
        cohort = "success_entry" if e["success"] else ("failure_entry" if e["ever_inside"] else "failure_closest")
        group = groups.setdefault(cohort,dict(episodes=0, width=Counter(), anchors=Counter(), window_presence=Counter(),
                                                whole_presence=Counter()))
        group["episodes"] += 1
        group["width"][width] += 1
        group["anchors"][e["anchor_mode"]] += 1
        group["window_presence"].update(hits.keys())
        group["whole_presence"].update(set(e["signal_steps"]["whole"]).intersection(MARKERS))
        if e["success"]:
            continue
        module = terminal_module(r["L2_terminal_branch"])
        terminal_groups[module][cohort] += 1
        all_signals = e["signal_steps"]["whole"]
        nav_steps = e["mode_steps"].get("navigate",0)
        stair_steps = sum(e["mode_steps"].get(m,0) for m in ("climb_stair","get_close_to_stair"))
        map_prints = all_signals.get("map_post_true",0)
        history = dict(any_navigate=nav_steps>0, printed_positive_cloud=map_prints>0,
                       candidate_processing_print=bool(all_signals.get("detected_candidate_print")),
                       navigate_without_positive_print=nav_steps>0 and not map_prints,
                       positive_print_never_navigate=map_prints>0 and nav_steps==0,
                       no_navigate_and_no_positive_print=nav_steps==map_prints==0,
                       at_least_half_stair_approach_or_climb=(2*stair_steps>=e["action_count"]),
                       entered_protocol=e["ever_inside"])
        histories[module]["n"] += 1
        histories[module].update(k for k,v in history.items() if v)
        overlays.append(dict(episode_uid=uid,scene_id=e["scene_id"],target_category=e["target_category"],
            original_logger=e["original_failure_label"],stdout_path=e["stdout_path"],policy_sha256=e["policy_sha256"],
            policy_hash_basis=e["policy_sha256_basis"],L1=r["L1"],L2=r["L2_terminal_branch"],
            terminal_module=module,terminal_step=int(r["last_step"]),terminal_action_lf=int(r["action_lf"]),
            terminal_branch_lf=int(r["branch_evidence_lf"]) if r["branch_evidence_lf"] else None,
            terminal_pre_viewpoint_m=float(r["terminal_pre_viewpoint_m"]),
            policy_xy_m=float(r["policy_xy_m"]) if r["policy_xy_m"] else None,
            L3_anchor=dict(kind=e["anchor_kind"], step=center, mode=e["anchor_mode"], action=e["anchor_action"],
                action_lf=e["anchor_action_lf"], viewpoint_m=e["anchor_distance_m"], width=width,
                recent_observations=hits, latest_literal_before_anchor=e["latest_event_strictly_before_anchor"]),
            L3_full_history=dict(action_count=e["action_count"],navigate_steps=nav_steps,
                positive_cloud_print_steps=map_prints,stair_approach_or_climb_steps=stair_steps),
            L4_causal_root="unknown", outstanding_evidence=GAPS[module], L5_intervention_recovery="untested"))
    report = dict(groups=groups,terminal_module_by_opportunity=terminal_groups,terminal_module_histories=histories,
        pairs=paired_summary(csv_rows(a.pairs),episodes,observations),
        failed_roots=dict(overlay_rows=len(overlays),causally_established=0,recovery_tests=0),
        markers=list(MARKERS), required_followup_by_terminal_module=GAPS,
        scope="Presence per UID through the anchor in at most six decisions. No print means unobserved. "
              "The closest failure anchor uses hindsight. Controls can recur across links.",
        sha256={str(f):checksum(f) for f in paths+[Path(__file__)]})
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/"failure_module_evidence.jsonl").open("x",encoding="utf-8") as f:
        for r in sorted(overlays,key=lambda o:o["episode_uid"]):
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    (a.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"Reviewed {len(episodes)} episodes; wrote {len(overlays)} failure evidence records")


if __name__ == "__main__":
    main()
