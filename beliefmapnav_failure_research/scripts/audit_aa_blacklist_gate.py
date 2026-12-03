"""Score a single candidate-release gate on frozen, passive A/A observer trajectories."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from aa_observer import DIGESTS
from audit_aa_candidate_sources import jsonl
from build_episode_index import checksum


# In the pinned v2 policy L285 rejects XY distance <2.0; L293 changes the
# target identity if displacement >0.2. Observer coordinates are rounded to
# six decimal places. Do not resolve a threshold crossing in that small band.
RADIUS = 2.0
STABLE = 0.2
DISTANCE_MARGIN = 0.000003


def evidence(row, hit, prior):
    ids = hit["best"]["source_ids"]
    if len(ids) != 1:
        return None, "selected_point_has_multiple_sources"
    sid = ids[0]
    masks = [e for e in prior if e["kind"] == "mask" and e["source"] == sid]
    writes = [e for e in prior if e["kind"] == "append" and e["source"] == sid]
    if len(masks) != 1 or len(writes) != 1:
        return None, "no_unique_current_source_write"
    m, w = masks[0], writes[0]
    if not 0 < w["trusted"] == w["after"] - w["before"]:
        return None, "new_write_not_wholly_trusted"
    views = [v for v in row["views"] if v["camera"] == m["camera"]]
    if len(views) != 1:
        raise ValueError("Mask does not identify one camera")
    v = views[0]
    rgb = v.get("rgb_sha256")
    if rgb is None:
        return None, "missing_source_rgb_digest"
    if len(rgb) != 64 or any(c not in "0123456789abcdef" for c in rgb):
        raise ValueError("Malformed RGB digest")
    return dict(t=row["t"], source=sid, rgb_sha256=rgb, camera_xyz=v["camera_xyz"],
                view_floor=v["floor"], label=m["label"], score=m["score"],
                trusted_rows=w["trusted"], goal=hit["goal"]), None


def analyse(header, rows):
    if header["schema"] != 1 or header["source_sha256"] != DIGESTS:
        raise ValueError("Observer sources or schema differ from the frozen v2 recorder")
    anchors, hits = [], []
    per_anchor = {}
    seen_sources = set()
    prefix = hashlib.sha256()
    steps = 0
    # The episode is initialized with last=None and min_distance=inf. Every
    # gate cancellation restores both. A non-null accepted lookup may update
    # last; only the navigate branch later writes min_distance.
    known_reset_state = True
    last_reset = None
    for t, row in enumerate(rows):
        if row["t"] != t:
            raise ValueError("Discontinuous decision clock")
        steps += 1
        events = row["events"]
        for event in events:
            if event["kind"] == "mask":
                if event["source"] in seen_sources:
                    raise ValueError("Repeated segmentation source ID")
                seen_sources.add(event["source"])
        cancels = [(i,e) for i,e in enumerate(events)
                   if e["kind"] in {"near_limit", "attempt_limit", "blacklist_hit"}]
        if len(cancels) > 1:
            raise ValueError("More than one gate decision in a time step")
        for i, e in cancels:
            prior = events[:i]
            lookups = [p for p in prior if p["kind"] == "lookup"]
            if len(lookups) != 1:
                raise ValueError("Missing unique pre-gate lookup")
            lookup = lookups[0]
            if (lookup["source"] != e["best"] or lookup["goal"] is None
                    or math.dist(e["goal"], lookup["goal"]) > DISTANCE_MARGIN
                    or lookup["class_points"] != e["before"]
                    or i+1 >= len(events) or events[i+1]["kind"] != "reset_done"):
                raise ValueError("Cannot link gate to the selected lookup and its reset")
            if e["kind"] != "blacklist_hit":
                anchors.append(dict(t=t, xy=e["goal"], floor=lookup["floor"], reason=e["kind"]))
                per_anchor[t] = []
                continue
            distances = [(a, math.dist(e["goal"], a["xy"])) for a in anchors]
            inside = [(a,d) for a,d in distances if d < RADIUS - DISTANCE_MARGIN]
            borderline = [a for a,d in distances if abs(d-RADIUS) <= DISTANCE_MARGIN]
            if not inside and not borderline:
                raise ValueError("Recorded blacklist hit without a matching prior insertion")
            sample, reason = evidence(row, e, prior)
            rec = dict(t=t, goal=e["goal"], floor=lookup["floor"], counter=e["counter"],
                       attempts=e["attempts"], xy=row["xy"], mode_before=row["mode_before"],
                       prior_actions_sha256=prefix.hexdigest(), baseline_action=row["action"],
                       baseline_mode=row["mode"], baseline_goal_after=row["goal_after"],
                       baseline_pointnav_calls=[dict(goal=p["goal"], allow_stop=p["allow_stop"])
                                                for p in events if p["kind"] == "pointnav"],
                       anchor_t=None, anchor_distance_m=None, sample=sample,
                       baseline_rejection=True, witness=None,
                       reset_memory_known=known_reset_state, previous_reset_t=last_reset,
                       native_caps_definitely_pass=(e["counter"]+1 <= 20 and e["attempts"] <= 80))
            if borderline:
                reason = "blacklist_radius_rounding_ambiguity"
            elif len(inside) != 1:
                reason = "multiple_matching_xy_blacklist_entries"
            else:
                anchor, distance = inside[0]
                rec.update(anchor_t=anchor["t"], anchor_distance_m=distance)
                if anchor["floor"] != lookup["floor"]:
                    reason = "anchor_floor_differs"
                elif sample and sample["view_floor"] != lookup["floor"]:
                    reason = "source_floor_differs"
            if reason:
                rec["eligibility"] = reason
                hits.append(rec)
                continue
            history = per_anchor[anchor["t"]]
            rounding_ambiguous = False
            for prev in reversed(history):
                if prev["label"] != sample["label"] or prev["rgb_sha256"] == sample["rgb_sha256"]:
                    continue
                d = math.dist(prev["goal"], sample["goal"])
                if abs(d-STABLE) <= DISTANCE_MARGIN:
                    rounding_ambiguous = True
                if d < STABLE - DISTANCE_MARGIN:
                    rec["witness"] = dict(t=prev["t"], source=prev["source"],
                                          goal_distance_m=d, rgb_sha256=prev["rgb_sha256"],
                                          camera_translation_m=math.dist(prev["camera_xyz"], sample["camera_xyz"]))
                    break
            history.append(sample)
            if rec["witness"] is not None:
                rec["eligibility"] = "paired_new_support"
            elif rounding_ambiguous:
                rec["eligibility"] = "support_distance_rounding_ambiguity"
            else:
                rec["eligibility"] = "no_qualifying_observed_prior_support"
            hits.append(rec)
        if cancels:
            last_reset = t
            known_reset_state = row["mode"] != "navigate"
        elif row["mode"] == "navigate" or any(e["kind"] == "lookup" and e["goal"] is not None for e in events):
            known_reset_state = False
        prefix.update(bytes([row["action"]]))
    if steps == 0:
        raise ValueError("Empty trajectory")
    qualifying = [r for r in hits if r["witness"] is not None]
    first = qualifying[0] if qualifying else None
    return dict(uid=header["uid"], steps=steps, actions_sha256=prefix.hexdigest(), anchors=anchors,
                hits=len(hits), eligibility_counts=dict(Counter(r["eligibility"] for r in hits)),
                first_eligible_step=first["t"] if first else None,
                later_eligible_steps_on_unchanged_baseline=[r["t"] for r in qualifying[1:]], records=hits)


def compare_first_gate(episode, kernels):
    import numpy as np
    from validate_blacklist_gate import evaluate

    first = episode["first_eligible_step"]
    if first is None:
        return dict(status="no_observed_eligible_prefix")
    r = next(r for r in episode["records"] if r["t"] == first)
    if not r["reset_memory_known"]:
        return dict(status="missing_last_goal_or_min_distance_after_prior_accepted_lookup", t=first)
    entries = [a["xy"] for a in episode["anchors"] if a["t"] < first]
    inputs = dict(goal=np.array(r["goal"], np.float32), xy=np.array(r["xy"], np.float32),
                  entries=entries, counter=r["counter"], attempts=r["attempts"],
                  mode=r["mode_before"], last=None, min_distance=math.inf)
    # Inputs have 6 decimal places. A second distance test (goal to robot)
    # matters to the counter only if the preceding mode was navigate.
    if inputs["mode"] == "navigate" and abs(math.dist(r["xy"], r["goal"])-RADIUS) <= DISTANCE_MARGIN:
        return dict(status="goal_to_robot_distance_rounding_ambiguity", t=first)
    original, switched = kernels[:2]
    baseline = evaluate(original, inputs, False)
    disabled = evaluate(switched, inputs, False)
    if baseline != disabled or baseline["goal"] is not None or baseline["reset_calls"] != 1:
        raise ValueError("Original and disabled probe do not reproduce the logged blacklist rejection")
    released = evaluate(switched, inputs, True)
    result = dict(status="paired_evaluation_of_v2_gate_only", t=first, previous_reset_t=r["previous_reset_t"],
                last_before=None, min_distance_before="inf", entries_before=entries, baseline=baseline,
                disabled_equal=True, admit_once=released, episode_outcome_under_intervention=None)
    if len(kernels) == 3:
        from validate_blacklist_gate import classify_dispatch
        result["dispatch"] = classify_dispatch(kernels[2], r, released)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--v2-policy", type=Path, help="also execute the original gate and one-step exception on the first eligible prefix")
    args = parser.parse_args()
    kernels = None
    if args.v2_policy:
        from validate_blacklist_gate import compile_gate, navigate_dispatch
        kernels = compile_gate(args.v2_policy, False), compile_gate(args.v2_policy, True), navigate_dispatch(args.v2_policy)
    episodes = []
    for path in args.traces:
        rows = iter(jsonl(path))
        episode = analyse(next(rows), rows)
        episode.update(trace=str(path), trace_sha256=checksum(path))
        if kernels:
            episode["source_gate_pair"] = compare_first_gate(episode, kernels)
        episodes.append(episode)
    if len({r["uid"] for r in episodes}) != len(episodes):
        raise ValueError("Expected one baseline observer trajectory per episode")
    report = dict(analysis="frozen baseline, single-decision release eligibility",
                  rule=dict(blacklist_radius_m=RADIUS, stable_xy_m=STABLE,
                            rounding_margin_m=DISTANCE_MARGIN, source_sha256=DIGESTS,
                            evidence="two post-insertion hits at distinct steps with a fresh single-source "
                            "selected coordinate from a wholly trusted write, distinct image digests, "
                            "same label and floor, one common blacklist entry and stable candidate XY"),
                  interpretation="After the first eligible decision later hits describe only the original "
                  "trajectory. Different images may have the same camera centre. No instance identity, "
                  "action, success, SPL or recovery under intervention is inferred.",
                  script_sha256=checksum(Path(__file__)), episodes=episodes)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    for e in episodes:
        print(e["uid"], e["hits"], e["eligibility_counts"], e["first_eligible_step"])


if __name__ == "__main__":
    main()
