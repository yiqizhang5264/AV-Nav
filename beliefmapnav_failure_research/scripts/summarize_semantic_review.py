"""Join six-frame replay windows to original stdout events and any frozen visual readings."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from build_episode_index import checksum
from link_review_evidence import actions_for_pilot
from paired_pilot import read_rows
from prepare_review_packets import six_steps, write_csv


def keyed(rows, fields):
    result = {tuple(r[k] for k in fields): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate rows on {fields}")
    return result


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


digest = lru_cache(maxsize=None)(checksum)


def recorded_pilot(meta, index_hash):
    csv_files = [(Path(p), h) for p, h in meta["input_sha256"].items() if p.endswith(".csv")]
    if len(csv_files) != 2 or sum(h == index_hash for _, h in csv_files) != 1:
        raise ValueError("Replay requires the same audited master index and one window CSV")
    path, expected = next((p, h) for p, h in csv_files if h != index_hash)
    if digest(path) != expected:
        raise ValueError(f"Window specification changed: {path}")
    return path


def check_overlaps(rows):
    by_step = defaultdict(list)
    for r in rows:
        by_step[r["episode_uid"], r["policy_step"]].append(r)
    overlaps = []
    for (uid, t), values in by_step.items():
        if len(values) < 2:
            continue
        annotated = [r for r in values if r["semantic_presence"] != "unknown"]
        if len({(r["target_pixels"], r["goal_instance_pixels_json"], r["image_pixels"])
                for r in annotated}) > 1:
            raise ValueError(f"Conflicting accepted counts for {uid} step {t}")
        overlaps.append(dict(episode_uid=uid, policy_step=t, run_ids=[r["run"] for r in values],
                             accepted_runs=[r["run"] for r in annotated]))
    return overlaps


def joined_frame(run, record, frame, episode, events, visual):
    uid, t = episode["episode_uid"], frame["step"]
    rgb = frame["rgb"]
    action, = [e for e in events if e["event"] == "chosen_action"]
    path = Path(episode["image_dir"]) / f"{t}.jpg"
    if (action["value"] != frame["action"] or path != Path(rgb["source"]) or digest(path) != rgb["sha256"]
            or not int(episode["stdout_start_line"]) <= action["stdout_line"] <= int(episode["stdout_stats_line"])):
        raise ValueError(f"Original log or image disagrees for {uid} step {t}")
    if visual and (Path(visual["source_image"]) != path or int(visual["stdout_action_line"]) != action["stdout_line"]
                   or int(visual["action"]) != action["value"] or visual["mode"] != action["mode"]):
        raise ValueError(f"Frozen visual evidence disagrees with source log for {uid} step {t}")
    printed = [e for e in events if e["event"] != "chosen_action"]
    if visual and json.loads(visual["printed_events_json"]) != printed:
        raise ValueError(f"Changed printed event sequence for {uid} step {t}")
    geometry_ok, identity_ok = record["geometry"]["aligned"], record["instance_mapping"]["aligned"]
    sem = frame["historical_semantics"]
    presence, counts, count, fraction, total = "unknown", None, None, None, None
    if sem is not None:
        if not (geometry_ok and identity_ok and rgb["aligned"]):
            raise ValueError(f"Replay released semantics despite a failed gate for {uid} step {t}")
        counts = sem["instance_pixels"]
        count, fraction, total = sem["target_pixels"], sem["target_fraction"], sem["total_pixels"]
        ids = {str(g["semantic_id"]) for g in record["instance_mapping"]["goals"]}
        if (set(counts) != ids or any(type(n) != int or n < 0 for n in counts.values())
                or sum(counts.values()) != count or not 0 <= count <= sem["known_instance_pixels"] <= total
                or total <= 0 or abs(count / total - fraction) > 1e-12):
            raise ValueError(f"Invalid accepted counts for {uid} step {t}")
        presence = "present" if count else "absent"
    map_events = [e["value"] for e in printed if e["event"] == "map_has_target"]
    return dict(run=run, episode_uid=uid, scene_id=episode["scene_id"], target_category=episode["target_category"],
                original_success=episode["success"], policy_step=t, action=action["value"], mode=action["mode"],
                stdout_action_line=action["stdout_line"], stdout_path=episode["stdout_path"],
                map_has_target_prints_json=packed(map_events), printed_events_json=packed(printed),
                original_rgb=str(path), original_rgb_sha256=rgb["sha256"], frozen_visual_review=bool(visual),
                visual_window=visual.get("window"), visual_frame=visual.get("frame"),
                target_appearance_A=visual.get("target_appearance_A"), target_appearance_B=visual.get("target_appearance_B"),
                visible_overlay_A=visual.get("visible_overlay_A"), visible_overlay_B=visual.get("visible_overlay_B"),
                geometry_aligned=geometry_ok, instance_mapping_aligned=identity_ok, rgb_aligned=rgb["aligned"],
                rgb_absolute_passed=rgb["absolute_match_passed"], wrong_step_indistinguishable=rgb["wrong_step_indistinguishable"],
                archived_near_duplicates_json=packed(rgb["near_duplicate_archived_steps"]),
                replay_near_duplicates_json=packed(rgb["near_duplicate_replay_steps"]),
                rgb_mae=rgb["masked_errors"]["mae"], rgb_p95=rgb["masked_errors"]["p95"],
                wrong_minus_own_mae=rgb["best_wrong_minus_own_mae"], semantic_presence=presence,
                target_pixels=count, image_pixels=total, target_fraction=fraction,
                goal_instance_pixels_json=packed(counts) if counts is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "pilot", "historical_frame_evidence", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("replay_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    if len({p.name for p in args.replay_dirs}) != len(args.replay_dirs):
        parser.error("Expected distinct replay directory names")
    pilot = read_rows(args.pilot)
    original = keyed(pilot, ["episode_uid"])
    if len(pilot) != 12:
        raise ValueError("Supply the original 12-episode review pilot")
    index = {uid: r for (uid,), r in keyed(read_rows(args.index), ["episode_uid"]).items()}
    frozen = keyed(read_rows(args.historical_frame_evidence), ["episode_uid", "policy_step"])
    expected = {(r["episode_uid"], str(t)) for r in pilot for t in six_steps(
        *(int(r[k]) for k in ("first_window_step", "center_step", "last_window_step")))}
    if expected != set(frozen):
        raise ValueError("Frozen visual readings do not cover the six original steps per pilot episode")
    logs = actions_for_pilot(index, pilot)
    by_step = defaultdict(list)
    action_hashes = {}
    for uid, events in logs.items():
        for event in events:
            by_step[uid, event["policy_step"]].append(event)
        actions = [e["value"] for e in events if e["event"] == "chosen_action"]
        action_hashes[uid] = hashlib.sha256(bytes(actions)).hexdigest()
    rows, runs = [], {}
    inputs = [args.index, args.pilot, args.historical_frame_evidence, Path(__file__)]
    for folder in args.replay_dirs:
        archive, summary = folder/"windows.jsonl", folder/"summary.json"
        meta = json.loads(summary.read_text(encoding="utf-8"))
        window_path = recorded_pilot(meta, digest(args.index))
        specified = keyed(read_rows(window_path), ["episode_uid"])
        inputs += [archive, summary, window_path]
        records = [json.loads(s) for s in archive.read_text(encoding="utf-8").splitlines()]
        if [r["episode_uid"] for r in records] != meta["selected"] or len(set(meta["selected"])) != len(records):
            raise ValueError(f"Replay UID sequence disagrees with {summary}")
        run_rows, failures = [], {}
        for record in records:
            uid = record["episode_uid"]
            episode, slot, design = index[uid], original[uid,], specified[uid,]
            for field in ("scene_id", "target_category", "stdout_path", "stdout_start_line", "stdout_stats_line"):
                if design[field] != slot[field] or slot[field] != episode[field]:
                    raise ValueError(f"Changed original {field} for {uid}")
            if "error" in record:
                failures[uid] = record["error"]
                continue
            steps = six_steps(*(int(design[k]) for k in ("first_window_step", "center_step", "last_window_step")))
            if ([f["step"] for f in record["frames"]] != steps or record["target_category"] != episode["target_category"]
                    or record["episode_row_sha256"] != episode["dataset_row_sha256"]
                    or record["actions_sha256"] != action_hashes[uid]):
                raise ValueError(f"Replayed frames, dataset row or actions disagree for {uid} in {folder}")
            for frame in record["frames"]:
                t = frame["step"]
                run_rows.append(joined_frame(folder.name, record, frame, episode, by_step[uid,t],
                                             frozen.get((uid, str(t)), {})))
        c = Counter(r["semantic_presence"] for r in run_rows)
        totals = dict(completed=len(records)-len(failures), probe_failed=len(failures),
                      sampled_frames=len(run_rows), released_frames=c["present"] + c["absent"])
        if any(v != meta["counts"].get(k, 0) for k, v in totals.items()):
            raise ValueError(f"Recomputed run counts disagree with {summary}")
        runs[folder.name] = dict(**totals, semantic_presence=dict(c), source_windows=str(archive),
                                 window_spec=str(window_path), selected=meta["selected"], failed_episodes=failures,
                                 frozen_visual_rows=sum(r["frozen_visual_review"] for r in run_rows))
        rows.extend(run_rows)
    overlaps = check_overlaps(rows)
    if not rows:
        raise ValueError("No completed replay windows in supplied run directories")
    result = dict(frame_rows=len(rows), distinct_uid_steps=len({(r["episode_uid"],r["policy_step"]) for r in rows}),
                  overlapping_uid_steps=len(overlaps), overlaps=overlaps, runs=runs,
                  input_sha256={str(p):digest(p) for p in inputs})
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out/"frames.csv", rows)
    (args.out/"summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("frame_rows","distinct_uid_steps","overlapping_uid_steps")}))


if __name__ == "__main__":
    main()
