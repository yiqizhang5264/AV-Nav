"""Join frozen semantic windows to issued actions, historical module messages and cached distances."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

from audit_module_events import csv_rows, dump_line, keyed
from prepare_review_packets import six_steps, write_csv
from summarize_semantic_review import digest, joined_frame, packed


HISTORY = {"vqa_normal_return", "vqa_selected_return", "vqa_color_return", "vqa_reject",
           "normal_mask_before_offset_gate", "selected_mask_after_offset_gate",
           "map_post_true", "map_post_false", "goal_invalidation", "existing_cloud_with_detection",
           "selected_detection_index", "frontier_cyclic_candidate_skip", "frontier_all_cyclic_fallback",
           "frontier_stop_current_floor", "frontier_stop_all_floors", "stair_frontier_disabled"}
SEM_COLS = ("original_rgb","original_rgb_sha256","geometry_aligned","instance_mapping_aligned",
            "rgb_aligned","rgb_absolute_passed","wrong_step_indistinguishable","archived_near_duplicates_json",
            "replay_near_duplicates_json","rgb_mae","rgb_p95","wrong_minus_own_mae","semantic_presence",
            "target_pixels","image_pixels","target_fraction","goal_instance_pixels_json")


@lru_cache(maxsize=None)
def semantic_ids(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        if "HM3D Semantic Annotations" not in f.readline():
            raise ValueError(f"Unknown semantic table format at {path}")
        ids = [int(r[0]) for r in csv.reader(f,skipinitialspace=True) if r]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate semantic ID in {path}")
    return frozenset(ids)


def verify_pixels(frame,record,ids):
    rgb=frame["rgb"]
    expected_rgb=bool(rgb["absolute_match_passed"] and not rgb["wrong_step_indistinguishable"]
                      and not rgb["near_duplicate_archived_steps"] and not rgb["near_duplicate_replay_steps"])
    hist={int(k):v for k,v in frame["replay_label_histogram"].items()}
    total=sum(hist.values())
    if (rgb["aligned"] != expected_rgb or any(type(n)!=int or n < 0 for n in hist.values())
            or total != record["camera"]["height"]*record["camera"]["width"]):
        raise ValueError(f"Invalid histogram or RGB gate at step {frame['step']}")
    known=sum(n for i,n in hist.items() if i>0 and i in ids)
    sem=frame["historical_semantics"]
    expected_release=bool(known and expected_rgb and record["instance_mapping"]["aligned"] and record["geometry"]["aligned"])
    if (sem is not None) != expected_release:
        raise ValueError(f"Inconsistent semantic release at step {frame['step']}")
    if sem is not None:
        goal={str(g["semantic_id"]):hist.get(g["semantic_id"],0) for g in record["instance_mapping"]["goals"]}
        if sem["instance_pixels"] != goal or sem["known_instance_pixels"] != known or sem["total_pixels"] != total:
            raise ValueError(f"Goal pixels disagree with the instance histogram at step {frame['step']}")


def selected_records(path, uids):
    opener = gzip.open if path.suffix == ".gz" else open
    found = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            uid = row["episode_uid"]
            if uid in uids:
                if uid in found:
                    raise ValueError(f"Duplicate {uid} in {path}")
                found[uid] = row
    if found.keys() != uids:
        raise ValueError(f"Selected UID coverage differs in {path}")
    return found


def check_trace(source, slot, replay, trace):
    rows = trace["rows"]
    if (replay["status"] != "aligned" or not rows or len(rows) != int(slot["policy_actions"])
            or len(rows) != replay["action_count"] or rows[-1]["action"] != int(slot["final_action"])
            or replay["episode_row_sha256"] != source["dataset_row_sha256"]
            or replay["success"] != int(source["success"])
            or ("success" if replay["success"] else "failure") != slot["side"]
            or trace["stdout_path"] != source["stdout_path"]
            or Path(source["image_dir"]) != Path(slot["original_image_dir"])):
        raise ValueError(f"Historical geometry, actions or source mismatch on {slot['episode_uid']}")
    for key in ("scene_id","target_category","stdout_path","stdout_start_line","stdout_stats_line"):
        if not str(slot[key]) == str(source[key]) == str(replay[key]):
            raise ValueError(f"Context mismatch on {slot['episode_uid']}: {key}")
    d = replay["cached_distance_trace_m"]
    if (len(d) != len(rows)+1 or any(row["policy_step"] != t or row["distance_m"] != d[t]
                                      for t,row in enumerate(rows))
            or d[int(slot["center_step"])] != float(slot["center_distance_m"])
            or hashlib.sha256(bytes(row["action"] for row in rows)).hexdigest() != replay["actions_sha256"]):
        raise ValueError(f"Timeline and distance replay disagree on {slot['episode_uid']}")
    expected = six_steps(*(int(slot[x]) for x in ("first_window_step","center_step","last_window_step")))
    if expected != json.loads(slot["sample_steps_json"]):
        raise ValueError("Changed sample steps")
    return expected


def history(rows, steps):
    selected = set(steps)
    first, prior, result = {}, {}, {}
    for row in rows:
        t = row["policy_step"]
        if t in selected:
            result[t] = {"latest_strictly_prior": dict(prior), "first_strictly_prior": dict(first)}
        locations = [(e["event"],e["lf"]) for e in row["events"] if e["event"] in HISTORY]
        if row["mode"] == "navigate":
            locations.append(("navigate_mode", row["action_line"]))
        for key,line in locations:
            prior[key] = [t,line]
            first.setdefault(key,[t,line])
    return result


def combine(source, slot, replay, trace, record, run):
    uid = source["episode_uid"]
    steps = check_trace(source, slot, replay, trace)
    center = int(slot["center_step"])
    rows = trace["rows"]
    prior = history(rows,steps)
    if "error" in record:
        return [], dict(episode_uid=uid, scene_id=source["scene_id"], target_category=source["target_category"],
                        side=slot["side"], anchor_kind=slot["anchor_kind"], anchor_step=center,
                        stratum_memberships=json.loads(slot["strata_json"]), planned_steps=steps,
                        render_error=record["error"], frames=0, anchor=None, positive_steps=[], accepted_zero_steps=[],
                        unknown_steps=steps, positive_observations=[], frame_counts={}, evidence_history_at_anchor=prior[center])
    if (record["actions_sha256"] != replay["actions_sha256"] or record["episode_row_sha256"] != replay["episode_row_sha256"]
            or record["dataset_sha256"] != replay["dataset_sha256"] or record["goals_key"] != replay["goals_key"]
            or record["target_category"] != source["target_category"] or [f["step"] for f in record["frames"]] != steps
            or digest(Path(record["semantic_table"])) != record["semantic_table_sha256"]):
        raise ValueError(f"Render identities or requested steps disagree on {uid}")
    frames, facts = [], []
    for frame in record["frames"]:
        t = frame["step"]
        row = rows[t]
        verify_pixels(frame,record,semantic_ids(Path(record["semantic_table"])))
        action = dict(event="chosen_action",value=row["action"],mode=row["mode"],stdout_line=row["action_line"])
        # Reuse the audited JPG SHA, per-instance release gates and count conservation.
        validated = joined_frame(run,record,frame,source,[action],{})
        sem = {k:validated[k] for k in SEM_COLS}
        d = replay["cached_distance_trace_m"][t]
        direct = row["events"]
        flags = set(row["derived_signals"])
        maps = [e["event"] for e in direct if e["event"] in ("map_post_true","map_post_false")]
        phase = "at" if t == center else ("before" if t < center else "after")
        common = dict(episode_uid=uid, scene_id=source["scene_id"], target_category=source["target_category"],
                      side=slot["side"], anchor_kind=slot["anchor_kind"], center_step=center, step=t,
                      relative_step=t-center, phase=phase, mode=row["mode"], action=row["action"], action_lf=row["action_line"],
                      stdout_path=trace["stdout_path"], cached_pre_distance_m=d, radius_m=replay["radius_m"],
                      eligible_pre=d<replay["radius_m"], candidate_marker="detected_candidate_print" in flags,
                      normal_mask_marker=any(e["event"]=="normal_mask_before_offset_gate" for e in direct),
                      selected_mask_marker=any(e["event"]=="selected_mask_after_offset_gate" for e in direct),
                      post_query_print=bool(maps), positive_post_print="map_post_true" in maps,
                      negative_post_print="map_post_false" in maps,
                      reject_print=any(e["event"]=="vqa_reject" for e in direct),
                      invalidation_print=any(e["event"]=="goal_invalidation" for e in direct))
        frames.append(dict(**common,**sem, stratum_memberships_json=slot["strata_json"],
                    events_json=packed(direct), derived_signals_json=packed(row["derived_signals"]),
                    history_json=packed(prior[t])))
        evidence = {k:common[k] for k in ("step","mode","action","action_lf","phase","cached_pre_distance_m",
                       "eligible_pre","candidate_marker","positive_post_print","negative_post_print","invalidation_print")}
        evidence.update(semantic_presence=sem["semantic_presence"], target_fraction=sem["target_fraction"],
                        target_pixels=sem["target_pixels"], events=direct, history=prior[t])
        facts.append(evidence)
    pos = [f for f in facts if f["semantic_presence"]=="present"]
    zero = [f for f in facts if f["semantic_presence"]=="absent"]
    unknown = [f for f in facts if f["semantic_presence"]=="unknown"]
    sem_summary = dict(episode_uid=uid,scene_id=source["scene_id"],target_category=source["target_category"],
                       stdout_path=trace["stdout_path"],side=slot["side"],anchor_kind=slot["anchor_kind"],anchor_step=center,
                       stratum_memberships=json.loads(slot["strata_json"]), frames=len(frames), planned_steps=steps,
                       anchor=next(f for f in facts if f["step"]==center), render_error=None,
                       positive_steps=[f["step"] for f in pos], accepted_zero_steps=[f["step"] for f in zero],
                       unknown_steps=[f["step"] for f in unknown], positive_observations=pos,
                       evidence_history_at_anchor=prior[center], positive_fraction_range=(
                           [min(f["target_fraction"] for f in pos),max(f["target_fraction"] for f in pos)] if pos else []),
                       frame_counts=count_frames(frames))
    return frames,sem_summary


def count_frames(rows):
    counts = Counter()
    for row in rows:
        label = row["semantic_presence"]
        counts[label] += 1
        counts["frames"] += 1
        counts["accepted"] += int(label != "unknown")
        if label == "present":
            counts["present_with_candidate_marker"] += int(row["candidate_marker"])
            counts["present_without_candidate_marker"] += int(not row["candidate_marker"])
            counts["present_with_positive_post_print"] += int(row["positive_post_print"])
            counts["present_in_navigate"] += int(row["mode"]=="navigate")
    return counts


def link_evidence(links, summaries, frames):
    members = defaultdict(set)
    used = set()
    pairs = []
    for link in links:
        group = link["stratum"]
        fu, su = link["failure_uid"], link["success_uid"]
        if (group,fu,su) in used:
            raise ValueError("Duplicate comparison link")
        used.add((group,fu,su))
        pair = dict(link)
        for uid, side in ((fu,"failure"),(su,"success")):
            if not uid:
                pair[side]=None
                continue
            s = summaries[uid]
            if (s["side"] != side or group not in s["stratum_memberships"] or
                    any(s[k] != link[k] for k in ("scene_id","target_category"))):
                raise ValueError(f"Changed stratum or case/control role on {uid}")
            members[group].add(uid)
            pair[side] = {k:s[k] for k in ("episode_uid","anchor_kind","render_error","anchor","frames",
                      "positive_steps","accepted_zero_steps","unknown_steps","positive_observations")}
        pairs.append(pair)
    if any({g for g,m in members.items() if uid in m} != set(s["stratum_memberships"])
           for uid,s in summaries.items()):
        raise ValueError("Window-UID and pair membership disagree")
    by_stratum = {}
    def coverage(ids):
        epi = [summaries[u] for u in ids]
        rows = [f for u in ids for f in frames[u]]
        return dict(unique_uids=len(ids), rendered_uids=sum(e["frames"]>0 for e in epi),
            uids_with_any_accepted=sum(bool(e["positive_steps"] or e["accepted_zero_steps"]) for e in epi),
            uids_with_any_positive=sum(bool(e["positive_steps"]) for e in epi), frames=count_frames(rows),
            anchor=count_frames([r for r in rows if r["phase"]=="at"]))
    for group, ids in list(members.items())+[("all_unique",set(summaries))]:
        by_stratum[group] = {side:coverage(sorted(u for u in ids if summaries[u]["side"]==side))
                             for side in ("failure","success")}
    return pairs,by_stratum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("index","pilot","links","replay","timeline","out"):
        p.add_argument(key,type=Path)
    p.add_argument("render_dirs",type=Path,nargs="+")
    args = p.parse_args()
    slots,index=keyed(csv_rows(args.pilot)),keyed(csv_rows(args.index))
    uids=set(slots)
    traces=selected_records(args.timeline,uids)
    replay=selected_records(args.replay,uids)
    links=csv_rows(args.links)
    all_frames,summaries={},{}
    inputs=[args.index,args.pilot,args.links,args.replay,args.timeline,Path(__file__)]
    design_path=args.pilot.with_name("design.json")
    design=json.loads(design_path.read_text(encoding="utf-8"))
    if (design["output_sha256"][args.pilot.name] != digest(args.pilot)
            or design["output_sha256"][args.links.name] != digest(args.links)):
        raise ValueError("Sample windows or comparison links differ from the frozen design")
    inputs.append(design_path)
    run_details={}
    for folder in args.render_dirs:
        meta_path, data_path = folder/"summary.json", folder/"windows.jsonl"
        inputs += [meta_path,data_path]
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        csv_hashes=[v for k,v in meta["input_sha256"].items() if k.endswith(".csv")]
        if sorted(csv_hashes) != sorted([digest(args.index),digest(args.pilot)]):
            raise ValueError(f"Different index or pilot used in {folder}")
        with data_path.open(encoding="utf-8") as f:
            records=[json.loads(line) for line in f]
        run_uids=[r["episode_uid"] for r in records]
        if (run_uids != meta["selected"] or len(set(run_uids)) != len(records)
                or not set(run_uids)<=uids or set(run_uids) & set(summaries)):
            raise ValueError(f"Unexpected or duplicate frozen render UIDs in {folder}")
        for record in records:
            uid=record["episode_uid"]
            all_frames[uid],summaries[uid]=combine(index[uid],slots[uid],replay[uid],traces[uid],record,str(folder))
        members=[summaries[u] for u in run_uids]
        observed=dict(completed=sum(r["render_error"] is None for r in members),
                      probe_failed=sum(r["render_error"] is not None for r in members),
                      sampled_frames=sum(r["frames"] for r in members),
                      released_frames=sum(len(r["accepted_zero_steps"])+len(r["positive_steps"]) for r in members))
        if any(meta["counts"].get(k,0) != v for k,v in observed.items()):
            raise ValueError(f"Render release accounting changed for {folder}")
        run_details[str(folder)]=observed
    if set(summaries) != uids:
        raise ValueError("The supplied render runs do not cover the selection")
    pairs,coverage=link_evidence(links,summaries,all_frames)
    report=dict(unique_windows=len(uids),selected_links=len(pairs),coverage=coverage,runs=run_details,
                inputs_sha256={str(p):digest(p) for p in inputs},
                evidence_scope=["A zero is sampled in-frame goal-instance area at an accepted pose. Unknown is not zero.",
                    "A positive target pixel count does not reveal the physical identity of a policy cloud, detector box, or stop goal.",
                    "Missing candidate prints do not establish detector absence. Historical last/first refs contain decision index and original stdout LF.",
                    "Each stratum counts unique UIDs and sampled steps; controls can be reused across pairs. The complete pilot is purposively sampled.",
                    "Distances use the full validated cached geodesic replay; RGB endpoint validation is only a release gate."])
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[f for u in slots for f in all_frames[u]]
    if rows:
        write_csv(args.out/"frames.csv",rows)
    for name,items in (("episodes",summaries.values()),("pairs",pairs)):
        with (args.out/(name+".jsonl")).open("x",encoding="utf-8") as f:
            for item in items:
                dump_line(f,item)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report["coverage"]["all_unique"]))


if __name__=="__main__":
    main()
