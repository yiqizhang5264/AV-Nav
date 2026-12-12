"""Compare frozen recent-surface orientation to source centering at the same route anchor."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from source_pair import digest, save


def cluster_interval(pairs):
    by_scene = defaultdict(list)
    for scene, difference in pairs:
        by_scene[scene].append(difference)
    if not by_scene:
        return None
    counts = np.array([[sum(values), len(values)] for values in by_scene.values()])
    indices = np.random.default_rng(419).integers(len(counts), size=(5000, len(counts)))
    draws = counts[indices].sum(axis=1)
    return np.quantile(draws[:, 0] / draws[:, 1], [.025, .975]).tolist()


def run(base, out):
    inputs = {
        "design": base / "route_visibility_envelope01/design.json",
        "score": base / "route_memory_scored01/rows.json",
    }
    results = json.loads(inputs["score"].read_text())
    design = json.loads(inputs["design"].read_text())["rows"]
    if [r["uid"] for r in results] != [r["uid"] for r in design]:
        raise ValueError("Route registrations differ")
    rows = []
    groups = defaultdict(list)
    for i, (record, registration) in enumerate(zip(results, design)):
        uid = record["uid"]
        if record["status"] != "bound":
            rows.append(dict(uid=uid, status=record["status"]))
            continue
        filename = f"{i:03d}_{uid.replace(':', '_')}.json"
        source = json.loads((base / "route_memory_yaw01" / filename).read_text())
        frozen = json.loads((base / "route_memory_yaw01/choices" / filename).read_text())
        actions = record["actions"]
        cue_steps = [cue["t"] for cue in frozen["cues"]]
        cohort = record["cohort"]
        row = dict(uid=uid, t=registration["t"], cohort=cohort, status="bound",
                   actions=actions, recent_cue_steps=cue_steps, complete_inventory=source["complete"],
                   stratum=registration["stratum"], arms={})
        for name in actions:
            endpoint = record["outcomes"]["yaw" + str(actions[name])]
            row["arms"][name] = dict(visible=endpoint["visibility"], role=endpoint["role"],
                                     instance=endpoint["instance"])
        rows.append(row)
        groups[cohort].append(row)

    summary = {}
    for cohort, members in groups.items():
        for arm in ("latest", "spatial"):
            stats = dict(bound=len(members), cue_history_only=0, no_measured_cue=0,
                         moves_differ=0, action_cost=0, current_action_cost=0)
            metrics = {}
            for metric in ("visible", "strong_matched"):
                pairs = []
                changed = []
                for row in members:
                    a, b = (row["arms"][name] for name in (arm, "current"))
                    if metric == "visible":
                        first, second = a["visible"], b["visible"]
                    else:
                        if not row["complete_inventory"] and "partial_or_unknown" in (a["role"], b["role"]):
                            continue
                        first, second = a["role"] == "strong_matched", b["role"] == "strong_matched"
                    if first is None or second is None:
                        continue
                    delta = int(first) - int(second)
                    pairs.append((row["uid"].split(":")[0], delta))
                    if delta:
                        changed.append(dict(uid=row["uid"], t=row["t"], delta=delta))
                gain = sum(d == 1 for _, d in pairs)
                loss = sum(d == -1 for _, d in pairs)
                metrics[metric] = dict(known=len(pairs), gain=gain, loss=loss, changed=changed,
                                       scene_cluster95=cluster_interval(pairs))
            for row in members:
                history = row["recent_cue_steps"]
                stats["no_measured_cue"] += int(not history)
                stats["cue_history_only"] += int(bool(history) and row["t"] not in history)
                stats["moves_differ"] += int(row["actions"][arm] != row["actions"]["current"])
                stats["action_cost"] += abs(row["actions"][arm])
                stats["current_action_cost"] += abs(row["actions"]["current"])
            summary[cohort + "/" + arm] = dict(**stats, metrics=metrics)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "design.json", dict(code=digest(Path(__file__)), inputs={k: digest(v) for k, v in inputs.items()},
         scope="Secondary, paired end-camera comparison to current-box centering on the same registered route anchors. Action counts differ between arms. Scene bootstrap within the available diagnostic sample; no population weighting or navigation efficacy inference."))
    save(out / "rows.json", rows)
    save(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.base, args.out)
