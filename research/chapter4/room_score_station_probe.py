"""CPU paired readout of one round of room-only smoothing on frozen two-view maps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def room_update(positions, scores):
    # A deliberately simple control. It does not know about walls or room labels.
    lookup = {tuple(pos): i for i, pos in enumerate(positions)}
    result = scores.copy()
    for i, pos in enumerate(positions):
        neighbors = []
        for axis in range(3):
            for delta in (-1, 1):
                adjacent = list(pos)
                adjacent[axis] += delta
                j = lookup.get(tuple(adjacent))
                if j is not None:
                    neighbors.append(scores[j])
        if neighbors:
            result[i] = 0.5 * (scores[i] + np.mean(neighbors))
    return result


def map_comparison(native, alternative):
    positions, _, confidence, _, _, native_gain, _ = native
    raw = alternative[4]
    lo, hi = raw.min() ** 2, raw.max() ** 2
    scaled = (raw ** 2 - lo) / (hi - lo) if hi != lo else raw
    after_gain = (1 - confidence) * scaled
    z = np.asarray(positions)[:, 2] * 0.25
    considered = (z > 0.1) & (z < 2.5)
    before = (native_gain > 0.01) & considered
    after = (after_gain > 0.01) & considered
    return dict(before_count=int(before.sum()), after_count=int(after.sum()),
                in_height=int(considered.sum()),
                enter=int((after & ~before).sum()), leave=int((before & ~after).sum()),
                absolute_delta_sum=float(np.abs(after_gain - native_gain)[considered].sum()),
                nontrivial_change=int(((np.abs(after_gain-native_gain) > 1e-6) & considered).sum()))


def intervention(station_function):
    def evaluate(grid, intrinsic, native, _unused, state, obs_range):
        positions, _, _, groups, raw, _, _ = native
        room = groups[:, 0]
        smoothed = room_update(positions, room)
        alternative = list(native)
        # The legacy station evaluator reads the full sum at index 4 and applies
        # view-specific normalization. It calls the second input "float".
        alternative[4] = raw + (smoothed - room)
        summary = dict(mapped_cells=len(room),
                       room_cells_changed=int((np.abs(smoothed - room) > 1e-7).sum()),
                       gain=map_comparison(native, alternative))
        if station_function is None:
            return summary
        station = station_function(grid, intrinsic, native, alternative, state, obs_range)
        for candidate in station["choices"]:
            for scores in candidate["scores"].values():
                scores["smoothed"] = scores.pop("float")
        for rule in station["best"].values():
            rule["smoothed"] = rule.pop("float")
        station.update(summary)
        return station
    return evaluate


def compare(current, previous, rule):
    original = []
    modified = []
    errors = []
    for candidate, archive in zip(current["choices"], previous["choices"]):
        if candidate["yaw"] != archive["yaw"]:
            raise ValueError("Inconsistent headings")
        pair = candidate["scores"][rule]
        original.append(pair["native"]["total"])
        modified.append(pair["smoothed"]["total"])
        errors.append(abs(original[-1] - archive["scores"][rule]["native"]["total"]))
    before, after = [current["best"][rule][key] for key in ("native", "smoothed")]
    gap = sorted(original, reverse=True)
    return dict(max_archive_error=max(errors), comparable=max(errors) < 1e-4,
                before=before, after=after, native_margin=gap[0] - gap[1],
                strict_choice_changed=before["ties"] == after["ties"] == 1 and before["yaw"] != after["yaw"],
                max_total_change=float(np.max(np.abs(np.subtract(original, modified)))),
                yaw_values_changed=int((np.abs(np.subtract(original, modified)) > 1e-6).sum()))


def main(a):
    library = a.library.resolve()
    sys.path.insert(0, str(library))
    import depth_dtype_replay as replay
    from depth_station import station
    cases = a.base / "depth_dtype_8036c28/cases.json"
    cache = a.base / "dtype_fields633e9c9"
    previous = a.base / "dtype_station9a6676b"
    a.out.mkdir(exist_ok=False, parents=True)
    protocol = dict(script_sha=sha(Path(__file__)), registry_sha=sha(cases),
                    libraries={n: sha(library / (n + ".py")) for n in
                               ("depth_station", "depth_dtype_replay", "voxel_context_source")},
                    scope="Two-frame cold start at the actual station; four hypothetical headings. No frontier set, movement, semantic truth or STOP.",
                    rule="One synchronous step, half self and half equal-weight observed six-neighbor mean on target-conditioned room contribution only. No new cells.",
                    primary="After the second RGB-D frame, compare unique winning headings; retain ties. Reproduce archived native scores within 1e-4.")
    if a.map_only:
        protocol.update(scope="Two-view cold-start map readout before any camera rendering. No heading, frontier or task outcome.",
                        primary="Verify both frames against existing map summaries. Score second frame only. Report absolute change and crossings at the original global map display gate (gain > 0.01).")
    (a.out / "design.json").write_text(json.dumps(protocol, indent=2))
    os.chdir(replay.POLICY)
    sys.path[:]=[str(replay.POLICY), *filter(None, read(replay.HISTORICAL)["paths"]), str(library)]
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    source = replay.POLICY / "vlfm/policy/itm_policy.py"
    z = np.load(cache / "text_0.npz")
    model = dict(texts=z["text"].tolist(), text_vectors=z["features"],
                 priors=replay.literal_priors(source),
                 ranges=replay.own_literal(source, "_objects_observation_dict"),
                 room_vectors=np.load(previous / "room_vectors.npy"))
    config = SimpleNamespace(cache=cache, station=intervention(None if a.map_only else station))
    rows = []
    cohorts = read(cases)
    # Match the archive's case order, including its Open3D range-buffer warmup.
    for split in ("fit", "development"):
        for sample in cohorts[split]:
            key = sample["row_sha256"]
            reference = previous / (key + ".json")
            history = read(reference)
            trial = replay.evaluate_case(sample, config, model)
            if history["row_sha256"] != key or trial["fold"] != split:
                raise ValueError("Different source identity")
            actual = trial["frames"][-1]["station"]
            old = history["frames"][-1]["station"]
            checks = ["n_mapped_cells", "mask_pixels", "projected_cells", "native",
                      "semantic_gain_gate", "retained_keys_changed", "room_label_denominator"]
            verified = all(frame[key] == archived[key] for key in checks
                           for frame, archived in zip(trial["frames"], history["frames"]))
            comparisons = dict(verified_map_summary=verified)
            if not a.map_only:
                for rule in ("nearest", "farthest"):
                    comparisons[rule] = compare(actual, old, rule)
            row = dict(scene=trial["scene"], category=trial["category"], split=split,
                       row=sample["row_index"], uid=key, archive_sha=sha(reference),
                       comparisons=comparisons, station=actual)
            rows.append(row)
            (a.out / (key + ".json")).write_text(json.dumps(row, indent=2))
            print(split, trial["scene"], comparisons, flush=True)
    (a.out / "results.json").write_text(json.dumps(dict(protocol=protocol, rows=rows), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-only", action="store_true")
    for name in ("base", "library", "out"):
        parser.add_argument(name, type=Path)
    main(parser.parse_args())
