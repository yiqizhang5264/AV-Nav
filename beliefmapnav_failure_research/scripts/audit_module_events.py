"""Link historical module messages to issued decisions, with an independent replay anchor."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

from build_episode_index import checksum
from screen_endpoints import STEP


# Only literal policy messages short enough to identify their call sites. Prefix rows for
# VQA identify a return, not its parsed answer (free-text responses can span lines).
EXACT = {
    b"check has the target object for navigation": "existing_cloud_with_detection",
    b"compare the detections": "multiple_detection_comparison",
    b"ignore the detection": "vqa_reject",
    b"update the object map": "normal_mask_before_offset_gate",
    b"update the object_map": "selected_mask_after_offset_gate",
    b"invalid navigation goal, explore": "goal_invalidation",
    b"No frontiers found during exploration, stopping.": "frontier_stop_current_floor",
    b"In all floors, no frontiers found during exploration, stopping.": "frontier_stop_all_floors",
    b"Suppressed cyclic frontier.": "frontier_cyclic_candidate_skip",
    b"All frontiers are cyclic. Just choosing the closest one.": "frontier_all_cyclic_fallback",
    b"Might stop, change to move forward.": "internal_stop_replaced_forward",
    b"Might close, change to move forward.": "stair_close_forward",
    b"Might false recognize down stairs, change to other mode.": "stair_recognition_abandoned",
    b"climb stair success!!!!": "stair_routine_success",
    b"invalid depth": "voxel_invalid_depth",
    b"Warning: The resulting concave hull is not a Polygon.": "voxel_nonpolygon_hull",
    b"error: can not find all the active confidence in conf_hash_map": "voxel_confidence_key_mismatch",
    b"error: can not find all the active confidence in conf_hash_map with None": "voxel_confidence_key_mismatch",
}
PREFIX = {
    b"answer nomal:": "vqa_normal_return",
    b"answer choose:": "vqa_selected_return",
    b"answer_color:": "vqa_color_return",
    b"object_idx:": "selected_detection_index",
    b"Unparseable VQA response; treating as no:": "vqa_parse_fallback",
    b"Error while calculating concave hull:": "voxel_hull_exception",
    b"Distance Change:": "stair_approach_progress_checked",
    b"Climb Stair -- Distance Change:": "stair_climb_progress_checked",
}
NUMBER = {
    b"cur_dis_to_goal:": "goal_xy_m",
    b"origin theta:": "origin_theta_rad",
    b"self.navigation_steps:": "near_navigation_counter",
    b"np.linalg.norm(goal_point[:2] - robot_xy[:2]):": "existing_cloud_distance_xy_m",
}

BRANCHES = {
    "detected_candidate_print": "At least one source-located target-mask, verification or map query message. Silent cycles may still have filtered or unlogged detections.",
    "normal_marker_without_postcheck": "A normal mask marker occurs without a following has_object print before the next mask or decision. Normal branch prints before too_offset. Only an intact log supports interpreting this pattern as an offset-gate skip.",
    "write_returned": "A post-update has_object query ran. Neither True nor False identifies the current physical instance or number of added points.",
    "map_true_and_stair": "Positive post-update print and reported stair-approach or climbing mode share a decision cycle. No claim about goal after update_explored, filtering or floor switch.",
    "map_true_and_explore": "Positive update-time query and final explore mode in one cycle. The upstream mode assignment follows the ordinary no-goal branch; resets, exploration updates and lookup intervene.",
    "map_true_and_navigate": "Positive update-time query and navigation mode share a decision. Identity of action goal remains unknown.",
    "source_located_reset_branch": "Invalidation, multi-candidate color selection, or selected mask after offset gate reached a branch containing a subsequent object-map reset. Other unprinted resets exist.",
    "frontier_terminal_message": "An explicit no-frontier STOP return from _explore. Neither the raw nor filtered frontier set is serialized.",
    "frontier_rank_branch": "At least one cyclic rejection or all-cyclic fallback inside the ranking routine. Ordinary ranking need not print.",
    "explore_inner_branch_under_other_mode": "Definitive _explore message before a Step whose reported mode is not explore; the reported mode and inner branch can differ.",
    "frontier_or_stair_disable": "The stair routines printed Frontier ... disabled due to no movement. Several call sites share the string, including a raw PointNav STOP; it cannot establish physical immobility.",
    "voxel_warning": "A source-located voxel/depth/hull error or warning. Its occurrence cannot identify affected candidate ordering or action.",
}
CANDIDATE = {"existing_cloud_with_detection", "multiple_detection_comparison", "vqa_reject",
             "normal_mask_before_offset_gate", "selected_mask_after_offset_gate", "vqa_normal_return",
             "vqa_selected_return", "vqa_color_return", "selected_detection_index", "map_post_true", "map_post_false"}


def event(raw):
    key = EXACT.get(raw)
    if key:
        return key, None
    if raw.startswith(b"have the target object?"):
        value = raw[len(b"have the target object?"):].strip()
        if value in (b"True", b"False"):
            return "map_post_" + value.decode().lower(), None
    if raw.startswith(b"Frontier ") and raw.endswith(b" is disabled due to no movement."):
        return "stair_frontier_disabled", None
    for prefix, name in NUMBER.items():
        if raw.startswith(prefix):
            value = float(raw[len(prefix):].strip())
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite printed {name}")
            return name, value
    for prefix, name in PREFIX.items():
        if raw.startswith(prefix):
            return name, None
    return None


def derived(events, mode):
    names = {e["event"] for e in events}
    flags = set()
    if names & CANDIDATE:
        flags.add("detected_candidate_print")
    # Account for multiple target detections in one cycle, keeping their order.
    waiting = False
    for e in events:
        k = e["event"]
        if k in ("normal_mask_before_offset_gate", "selected_mask_after_offset_gate"):
            if waiting:
                flags.add("normal_marker_without_postcheck")
            waiting = k == "normal_mask_before_offset_gate"
        elif k in ("map_post_true", "map_post_false"):
            waiting = False
    if waiting:
        flags.add("normal_marker_without_postcheck")
    if names & {"map_post_false", "map_post_true"}:
        flags.add("write_returned")
    if "map_post_true" in names:
        if mode in ("get_close_to_stair", "climb_stair"):
            flags.add("map_true_and_stair")
        elif mode in ("explore", "navigate"):
            flags.add("map_true_and_" + mode)
    if names & {"goal_invalidation", "vqa_color_return", "selected_mask_after_offset_gate"}:
        flags.add("source_located_reset_branch")
    if names & {"frontier_stop_current_floor", "frontier_stop_all_floors"}:
        flags.add("frontier_terminal_message")
    if names & {"frontier_cyclic_candidate_skip", "frontier_all_cyclic_fallback"}:
        flags.add("frontier_rank_branch")
    if mode != "explore" and flags & {"frontier_terminal_message", "frontier_rank_branch"}:
        flags.add("explore_inner_branch_under_other_mode")
    if "stair_frontier_disabled" in names:
        flags.add("frontier_or_stair_disable")
    if any(k.startswith("voxel_") for k in names):
        flags.add("voxel_warning")
    return sorted(flags)


def read_steps(source, replay, section):
    cycles, pending, trailing = [], [], []
    terminal = False
    for line, raw in section:
        raw = raw.strip()
        if line == int(source["stdout_stats_line"]):
            terminal = raw.startswith(b"episode_stats:") and ast.literal_eval(
                raw.split(b":", 1)[1].decode().strip()) == json.loads(source["metrics_json"])
            break
        if raw.startswith(b"Step:"):
            m = STEP.fullmatch(raw)
            if not m or int(m[1]) != len(cycles) or int(m[3]) not in range(6):
                raise ValueError(f"Incorrect Step marker at {source['episode_uid']}:{line}")
            t, mode, action = int(m[1]), m[2].decode(), int(m[3])
            cycles.append(dict(policy_step=t, mode=mode, action=action, action_line=line, events=pending))
            pending = []
        elif raw.startswith(b"Reach_stair_centroid:"):
            # BaseObjectNavPolicy.act prints this *after* the Step it belongs to.
            value = raw.split(b":", 1)[1].strip()
            if value in (b"True", b"False"):
                item = dict(event="stair_centroid_post", lf=line, value=value == b"True")
                (cycles[-1]["events"] if cycles else trailing).append(item)
        else:
            item = event(raw)
            if item:
                name, value = item
                pending.append(dict(event=name, lf=line, value=value))
    trailing.extend(pending)
    actions = bytes(row["action"] for row in cycles)
    if (not terminal or len(actions) != int(source["action_print_count"]) or not actions
            or hashlib.sha256(actions).hexdigest() != replay["actions_sha256"]):
        raise ValueError(f"Log identity, terminal metrics or action digest failed for {source['episode_uid']}")
    for row in cycles:
        row["derived_signals"] = derived(row["events"], row["mode"])
    return cycles, trailing


def flags(row):
    return {e["event"] for e in row["events"]} | set(row["derived_signals"])


def row_ref(row):
    return [row["policy_step"], row["action_line"]]


def summarize(source, replay, selection, cycles, trailing, margin):
    trace = replay["cached_distance_trace_m"]
    o = replay["opportunities"]
    if replay["status"] != "aligned" or len(trace) != len(cycles)+1:
        raise ValueError(f"Missing validated historical geometry for {source['episode_uid']}")
    first, nearest = o["first_step"], o["min_pre_step"]
    if selection:
        center = int(selection["center_step"])
        lo = int(selection["first_window_step"])
        hi = int(selection["last_window_step"])
        anchor_kind = "selected_window"
    else:
        center = first if first is not None else nearest
        lo, hi = max(0, center-margin), min(len(cycles)-1, center+margin)
        anchor_kind = "first_opportunity" if first is not None else "closest_approach"
    if not 0 <= lo <= center <= hi < len(cycles):
        raise ValueError(f"Bad event window in {source['episode_uid']}")
    occ = Counter()
    phase_counts = {k: Counter() for k in ("before", "at", "through_anchor", "window", "after", "whole")}
    first_refs, last_prior = {}, {}
    by_mode = Counter()
    for row in cycles:
        t = row["policy_step"]
        row["distance_m"] = trace[t]
        by_mode[row["mode"]] += 1
        occ.update(e["event"] for e in row["events"])
        f = flags(row)
        phase_counts["whole"].update(f)
        phase_counts["before" if t < center else ("at" if t == center else "after")].update(f)
        if t <= center:
            phase_counts["through_anchor"].update(f)
        if lo <= t <= hi:
            phase_counts["window"].update(f)
        for e in row["events"]:
            key = e["event"]
            loc = [t, e["lf"]]
            first_refs.setdefault(key, loc)
            if t < center:
                last_prior[key] = loc
    center_row = cycles[center]
    if first is not None:
        b = o["boundaries"][0]
        ref = cycles[first]
        if (ref["action"], ref["mode"], ref["action_line"]) != (b["first_action"], b["first_mode"], b["first_stdout_lf"]):
            raise ValueError(f"Indexed episode and first entry disagree for {source['episode_uid']}")
    identity = dict(episode_uid=source["episode_uid"], scene_id=source["scene_id"], target_category=source["target_category"],
                    success=int(source["success"]), anchor_kind=anchor_kind, anchor_step=center,
                    ever_inside=first is not None, first_eligible_step=first, closest_step=nearest,
                    min_pre_m=o["min_pre_m"], anchor_distance_m=trace[center], anchor_mode=center_row["mode"],
                    anchor_action=center_row["action"], anchor_action_lf=center_row["action_line"],
                    stdout_path=source["stdout_path"], original_failure_label=source["failure_reason"],
                    policy_sha256=(source["policy_sha256"] if source["policy_sha256_basis"] == "suite_manifest"
                                   else source["policy_sha256_inferred"]),
                    policy_sha256_basis=(source["policy_sha256_basis"] if source["policy_sha256_basis"] == "suite_manifest"
                                         else source["policy_sha256_inference_basis"]))
    summary = dict(**identity, action_count=len(cycles), anchor_window=[lo,hi], mode_steps=by_mode,
                   event_occurrences=occ, signal_steps=phase_counts, first_event=first_refs,
                   latest_event_strictly_before_anchor=last_prior, final_mode=cycles[-1]["mode"],
                   final_action=cycles[-1]["action"], first_navigate=next((row_ref(row) for row in cycles if row["mode"]=="navigate"), None),
                   unassigned_markers=trailing)
    window = dict(**identity, first_window_step=lo, last_window_step=hi, rows=cycles[lo:hi+1],
                  terminal=cycles[-1], latest_event_strictly_before_anchor=last_prior)
    return summary, window


def keyed(rows):
    result = {r["episode_uid"]:r for r in rows}
    if len(result) != len(rows) or not result:
        raise ValueError("Duplicate or empty UID list")
    return result


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump_line(f, item):
    f.write(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index","replay","out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--margin", type=int, default=5)
    args = parser.parse_args()
    if args.margin < 0:
        parser.error("Nonnegative margin required")
    index = keyed(csv_rows(args.index))
    with args.replay.open(encoding="utf-8") as f:
        replay = keyed([json.loads(line) for line in f])
    chosen = keyed(csv_rows(args.selection)) if args.selection else {}
    if set(index) != set(replay) or not chosen.keys() <= index.keys():
        raise ValueError("Index/replay/selection identities disagree")
    files = defaultdict(list)
    for uid in chosen or index:
        row, r = index[uid], replay[uid]
        if (row["scene_id"] != r["scene_id"] or row["target_category"] != r["target_category"] or
                int(row["success"]) != r["success"] or row["stdout_path"] != r["stdout_path"] or
                int(row["stdout_start_line"]) != r["stdout_start_line"] or int(row["stdout_stats_line"]) != r["stdout_stats_line"]):
            raise ValueError(f"Episode context mismatch for {uid}")
        files[row["stdout_path"]].append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    groups = {}
    with (args.out/"episodes.jsonl").open("x",encoding="utf-8") as episodes, (args.out/"windows.jsonl").open(
            "x", encoding="utf-8") as windows, gzip.open(args.out/"timeline.jsonl.gz","xt",encoding="utf-8",compresslevel=1) as timeline:
        for name, rows in sorted(files.items()):
            with Path(name).open("rb") as stream:
                lines = enumerate(stream,1)
                cursor = 1
                for row in sorted(rows, key=lambda x:int(x["stdout_start_line"])):
                    uid = row["episode_uid"]
                    start, end = int(row["stdout_start_line"]), int(row["stdout_stats_line"])
                    if not cursor <= start <= end:
                        raise ValueError(f"Overlapping stdout spans at {name}:{start}")
                    part = itertools.islice(lines, start-cursor, end-cursor+1)
                    cycles, tail = read_steps(row, replay[uid], part)
                    cursor = end+1
                    summary, window = summarize(row, replay[uid], chosen.get(uid), cycles, tail, args.margin)
                    dump_line(episodes, summary)
                    dump_line(windows, window)
                    dump_line(timeline, dict(episode_uid=uid, stdout_path=name, rows=cycles))
                    group_name = f"success_{summary['success']}_ever_{int(summary['ever_inside'])}"
                    group = groups.setdefault(group_name, dict(episodes=0, anchor_modes=Counter(), final_modes=Counter(),
                            episode_with_signal={phase:Counter() for phase in summary["signal_steps"]},
                            episode_with_terminal_signal=Counter()))
                    group["episodes"] += 1
                    group["anchor_modes"][summary["anchor_mode"]] += 1
                    group["final_modes"][summary["final_mode"]] += 1
                    group["episode_with_terminal_signal"].update(flags(cycles[-1]))
                    for phase, counts in summary["signal_steps"].items():
                        group["episode_with_signal"][phase].update(counts.keys())
    source_files = [args.index, args.replay, Path(__file__)] + ([args.selection] if args.selection else [])
    report = dict(represented=sum(g["episodes"] for g in groups.values()), groups=groups,
                  input_sha256={str(f):checksum(f) for f in source_files}, margin=args.margin,
                  selected_window_anchors=bool(chosen))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    dictionary = dict(derived=BRANCHES, literal={k.decode():v for k,v in EXACT.items()},
                      prefixes={k.decode():v for k,v in {**NUMBER,**PREFIX}.items()},
                      other_markers={"map_post_true/false":"have the target object? True/False after update_map returned",
                                     "stair_centroid_post":"Reach_stair_centroid follows its Step marker",
                                     "stair_frontier_disabled":"Frontier ... is disabled due to no movement."},
                      units={"event_occurrences":"literal messages, multiple per decision possible",
                             "signal_steps":"different decisions with a given message or source-located pattern",
                             "episode_with_signal":"Episode with at least one such decision in indicated phase",
                             "first_event/latest_event_strictly_before_anchor":"[zero-based decision, 1-based stdout LF]"},
                      limitations=["Missing print is unknown. Normal candidate processing can exit silently.",
                        "No complete raw detection set, cloud increment, per-instance lifecycle, frontier order, proposed active views or collision telemetry.",
                        "The policy's goal XY distance is distinct from Habitat legal-viewpoint geodesic distance.",
                        "Mode labels identify outer arbitration. STOP overrides and stair blacklist messages have multiple sources.",
                        "Voxel warnings are referenced to the next Step print. Their line interval does not establish whether a warning arose in map planning or rendering.",
                        "First closest approach uses an outcome-dependent minimum from the original trajectory."])
    (args.out/"dictionary.json").write_text(json.dumps(dictionary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v["episodes"] for k,v in groups.items()}))


if __name__ == "__main__":
    main()
