"""Summarize closest pre-decision legal-viewpoint distance and first eligible action."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from verify_full_opportunities import decision_mask, load_unique, sha256, trace_decisions


BANDS = ("below_protocol_radius", "radius_to_lt_0.5_m", "0.5_to_lt_1_m", "1_to_lt_3_m", "3_m_or_more")


def summarize(index, records):
    if not index or index.keys() != records.keys():
        raise ValueError("Expected identical master and replay episode IDs")
    groups = {}
    config_radii = {}
    for outcome in (0, 1):
        groups[str(outcome)] = dict(total=0, aligned=0, unknown_by_status=Counter(),
                                    distance_bands=dict.fromkeys(BANDS, 0), first_mode=Counter(),
                                    first_action=Counter(), first_mode_action=defaultdict(Counter))
    for uid, row in records.items():
        master = index[uid]
        for field in ("scene_id", "target_category", "stdout_path"):
            if row[field] != master[field]:
                raise ValueError(f"Master {field} mismatch for {uid}")
        for field, indexed in (("action_count", "action_print_count"), ("success", "success"),
                               ("stdout_start_line", "stdout_start_line"), ("stdout_stats_line", "stdout_stats_line")):
            if row[field] != int(master[indexed]):
                raise ValueError(f"Master {indexed} mismatch for {uid}")
        group = groups[str(row["success"])]
        group["total"] += 1
        if row["status"] != "aligned":
            if row["opportunities"] is not None:
                raise ValueError(f"Unvalidated opportunity summary on {uid}")
            group["unknown_by_status"][row["status"]] += 1
            continue
        if row["episode_row_sha256"] != master["dataset_row_sha256"]:
            raise ValueError(f"Dataset row hash mismatch for {uid}")
        n, radius, trace = row["action_count"], row["radius_m"], row["cached_distance_trace_m"]
        if not math.isfinite(radius) or not 0 < radius < .5:
            raise ValueError(f"Protocol radius incompatible with the requested bands on {uid}")
        old_radius = config_radii.setdefault(row["config_sha256"], radius)
        if old_radius != radius:
            raise ValueError(f"Inconsistent protocol radius for config on {uid}")
        mask = trace_decisions(trace, n, radius)
        op = row["opportunities"]
        if decision_mask(n, op["intervals"]) != mask or len(op["intervals"]) != len(op["boundaries"]):
            raise ValueError(f"Reported intervals/boundaries disagree with distance trace on {uid}")
        minimum = min(trace[:-1])
        if op["min_pre_m"] != minimum or op["min_pre_step"] != trace.index(minimum):
            raise ValueError(f"Reported minimum disagrees with pre-decision distances on {uid}")
        band = sum(minimum >= edge for edge in (radius, .5, 1., 3.))
        group["aligned"] += 1
        group["distance_bands"][BANDS[band]] += 1
        if op["first_step"] != (mask.index(True) if any(mask) else None):
            raise ValueError(f"First eligible decision mismatch on {uid}")
        if band == 0:
            entry = op["boundaries"][0]
            mode, action, lf = entry["first_mode"], entry["first_action"], entry["first_stdout_lf"]
            if (not isinstance(mode, str) or not mode or type(action) is not int or action not in range(6)
                    or (action == 0 and op["first_step"] != n-1)
                    or type(lf) is not int or not row["stdout_start_line"] <= lf < row["stdout_stats_line"]):
                raise ValueError(f"Invalid original first-entry decision locator on {uid}")
            group["first_mode"][mode] += 1
            group["first_action"][str(action)] += 1
            group["first_mode_action"][mode][str(action)] += 1
    for group in groups.values():
        group["unknown"] = sum(group["unknown_by_status"].values())
        if (sum(group["distance_bands"].values()) != group["aligned"]
                or group["aligned"] + group["unknown"] != group["total"]
                or sum(group["first_mode"].values()) != group["distance_bands"][BANDS[0]]
                or sum(group["first_action"].values()) != sum(group["first_mode"].values())
                or sum(sum(c.values()) for c in group["first_mode_action"].values()) != sum(group["first_mode"].values())):
            raise ValueError("First-entry and distance-band counts do not reconcile")
    return dict(by_original_success=groups, protocol_radii_by_run_config_sha256=config_radii,
                bands_m=["[0,r)", "[r,0.5)", "[0.5,1)", "[1,3)", "[3,infinity)"],
                actions={"0":"STOP", "1":"MOVE_FORWARD", "2":"TURN_LEFT", "3":"TURN_RIGHT",
                         "4":"LOOK_UP", "5":"LOOK_DOWN"},
                scope="Per episode, minimum legal-viewpoint geodesic distance before an issued action. "
                      "First mode/action is counted once per eligible episode at its earliest eligible decision.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "episodes", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    run_path = args.episodes.with_name("run.json")
    summary_path = args.episodes.with_name("summary.json")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sources = (args.index, args.episodes, run_path, summary_path, Path(__file__),
               Path(__file__).with_name("verify_full_opportunities.py"))
    hashes = {str(path): sha256(path) for path in sources}
    if (run["selection"] is not None or hashes[str(args.index)] not in run["input_sha256"].values()
            or hashes[str(args.episodes)] != summary["output_sha256"]):
        raise ValueError("Full run declaration or input/output digests disagree")
    records = load_unique(args.episodes)
    if (len(records) != run["expected"] or len(records) != summary["completed"]
            or len(records) != summary["expected"]
            or Counter(r["status"] for r in records.values()) != summary["status_counts"]):
        raise ValueError("Completion and status counts do not match the replay file")
    result = summarize(load_unique(args.index), records)
    result["input_sha256"] = hashes
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
