"""Evaluate a frozen range prior on two previously opened, disjoint start cohorts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter

from ray_relay import INVERSE_DEPTH
from ray_relay_observable import score
from ray_tail_calibration import distribution
from ray_tail_prospective_score import group_metrics
from voxel_context_source import digest, put


COHORTS = {
    "same_scene_fresh407": ("c633d436cf0789bb579464fbd0e2c77674c92848e28ace9207604cadd57b10db",
                            "2088bf3feb0e74d45465f0f97cff4f804c948e41aad2c13ace8b128df2e21b3c", 407),
    "development60": ("b3f1e4a1b319b8fa175fb6aed8c0ba4ff0289bee57e621be14e11eca3d3e4794",
                      "cc90bc1e2492abf17d05d0f3dc9b44bb1036752c5a9bcd841386bc3608813246", 60),
}
CALIBRATION = "ddcbfc95c8aa64b5a690f5161618a5844c596b3c2a902e95416fb37b4370b17e"


def inspect_rays(source, calibrated_depths, weights):
    # Identify the saturated pixels using the same finite-range observation
    # as the robot, then use unclipped values exclusively to evaluate forecasts.
    raw = source["depth"]
    mask = minimum_filter(source["predicted_mask"].astype(np.uint8), size=11,
                          mode="constant", cval=1) > 0
    ys, xs = np.where(mask & (np.clip(raw, 0.5, 5) == 5))
    samples = np.linspace(0, len(xs)-1, min(1024, len(xs)), dtype=int)
    xs, ys = xs[samples, None], ys[samples, None]
    truth = raw[ys, xs]
    valid = (truth[:, 0] > 5) & np.isfinite(truth[:, 0])
    if not valid.any():
        return None
    xs, ys, truth = xs[valid], ys[valid], truth[valid]
    observations = {}
    for distance in (0.25, 0.5, 1.0):
        actual = score(xs, ys, truth, distance)[:, 0].astype(float)
        predicted = {
            "point": score(xs, ys, np.array([[5.0]]), distance)[:, 0].astype(float),
            "censored": score(xs, ys, INVERSE_DEPTH[None, :], distance).mean(axis=1),
            "calibrated": score(xs, ys, calibrated_depths[None, :], distance) @ weights,
        }
        metrics = {"actual": float(actual.mean())}
        for method, probability in predicted.items():
            metrics[method] = float(probability.mean())
            metrics[method + "_brier"] = float(np.mean((probability - actual) ** 2))
        observations[str(distance)] = metrics
    return {"strict_pixels": int(valid.sum()), "exact_or_infinite": int((~valid).sum()),
            "forecasts": observations}


def main(args):
    proto_sha, rows_sha, size = COHORTS[args.cohort]
    files = [(args.calibration, CALIBRATION), (args.root/"protocol.json", proto_sha),
             (args.root/"outcomes.jsonl", rows_sha)]
    for path, expected in files:
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Frozen input mismatch at {path}")
    values, weights = distribution(json.loads(args.calibration.read_text())["near_bin_mass"])
    protocol = json.loads((args.root/"protocol.json").read_text())
    observed = {r["row_sha256"]: r for r in map(json.loads,(args.root/"outcomes.jsonl").open())}
    ids = {r["row_sha256"] for r in protocol["samples"]}
    if len(ids) != size or ids != set(observed):
        raise ValueError("Cohort identities differ")
    groups = Counter()
    counts = Counter()
    rows = []
    for episode in protocol["samples"]:
        uid = episode["row_sha256"]
        record = observed[uid]
        if not record["acquired"]:
            counts["no_cue"] += 1
            continue
        first = record["branches"]["stay"]["detections"][0]
        if first["confidence"] >= .8:
            counts["strong"] += 1
            continue
        counts["weak"] += 1
        overlap = max((c["mask_iou"] for c in first["gt"]), default=0.)
        group = "legal" if overlap >= .5 else ("partial" if overlap > 0 else "zero")
        groups[group] += 1
        episode_dir = args.root/f"{episode['scene']}_{episode['row_index']}"
        with np.load(episode_dir/"stay.npz") as source:
            result = inspect_rays(source, values, weights)
        if result:
            rows.append(dict(result, uid=uid, scene=episode["scene"], group=group,
                             category=episode["category"], row_index=episode["row_index"]))
    args.out.mkdir(parents=True, exist_ok=False)
    put(args.out/"rows.json", rows)
    put(args.out/"summary.json", dict(cohort=args.cohort, n=size, status=counts,
        groups_at_source=groups, strict_exposed=len(rows), groups=group_metrics(rows),
        exposed_categories=Counter(r["category"] for r in rows),
        exposed_scenes=len({r["scene"] for r in rows}), fit_sha=CALIBRATION,
        protocol=proto_sha, outcomes=rows_sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    for field in ("root","calibration","out"):
        parser.add_argument("--"+field, type=Path, required=True)
    main(parser.parse_args())
