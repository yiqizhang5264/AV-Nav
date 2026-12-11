"""Score cameras from past observations, then join independently archived outcomes.

The predict and evaluate commands deliberately have different inputs. The source
RGB-D archive may also contain semantic labels; only its depth array is opened.
"""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(content, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def indexed(rows):
    result = {row["name"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate camera identifier")
    return result


def require(test, message):
    if not test:
        raise ValueError(message)


def sensor_points(depth, mask, camera):
    height, width = depth.shape
    require((height, width) == mask.shape == (camera["height"], camera["width"]), "Sensor dimensions disagree")
    yy, xx = np.where(np.isfinite(depth) & (depth >= camera["min_depth"]) & (depth <= camera["max_depth"]))
    z = depth[yy, xx]
    points = np.column_stack(((xx - width / 2) * z / camera["focal"],
                              (yy - height / 2) * z / camera["focal"], z))
    return points, mask[yy, xx]


def projected_mask_pixels(points, hits, camera, camera_to_source):
    # Row vector formulation of inv(T_source_from_camera). Project the whole
    # scene; an original mask point only contributes if it is a first return.
    pose = np.asarray(camera_to_source, dtype=float)
    x, y, z = ((points - pose[:3, 3]) @ pose[:3, :3]).T
    height, width = camera["height"], camera["width"]
    indices = np.flatnonzero((z >= camera["min_depth"]) & (z <= camera["max_depth"]))
    u = np.rint(width / 2 + camera["focal"] * x[indices] / z[indices]).astype(int)
    v = np.rint(height / 2 + camera["focal"] * y[indices] / z[indices]).astype(int)
    inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
    at = v[inside] * width + u[inside]
    indices = indices[inside]
    depthbuf = np.full(height * width, np.inf)
    np.minimum.at(depthbuf, at, z[indices])
    first_mask = hits[indices] & (z[indices] == depthbuf[at])
    return int(np.unique(at[first_mask]).size)


def predict(args):
    rig = read(args.actions)
    cameras = read(args.cameras)
    posterior = read(args.posterior)
    plans = indexed(rig["plans"])
    frame = rig["camera"]
    require(cameras["source_uid"] == posterior["episode"] and cameras["step"] == posterior["t"],
            "Posterior and proposed cameras do not share an origin")
    camera_rows = indexed(cameras["candidates"])
    require(plans.keys() == camera_rows.keys(), "Mismatched candidate pool")
    with np.load(args.source_depth, allow_pickle=False) as archive:
        depth = archive["depth"]
    require(hashlib.sha256(depth.tobytes()).hexdigest() == posterior["depth_sha256"], "Source depth mismatch")
    require(digest(args.source_mask) == posterior["mask_sha256"], "Source segmentation mismatch")
    with Image.open(args.source_mask) as image:
        mask = np.asarray(image.convert("L")) > 0
    points, hits = sensor_points(depth, mask, frame)
    reference_count = projected_mask_pixels(points, hits, frame, np.eye(4))
    require(reference_count == int(hits.sum()), "Identity reprojection failed")
    prediction = {}
    for name, view in camera_rows.items():
        require(view["actions"] == plans[name]["actions"], "Prospective actions disagree")
        count = projected_mask_pixels(points, hits, frame, view["camera_to_t262_opencv"])
        scores = {"known_mask_projected_pixels": count}
        for eps, audit in posterior["thresholds_m"].items():
            raw = audit["views"][name]["scores"]
            for baseline in ("original_mean", "original_per_ray"):
                if baseline in scores:
                    require(scores[baseline] == raw[baseline], "Raw scores changed across depth tolerances")
                scores[baseline] = raw[baseline]
            for method in ("depth_per_ray", "association_per_ray"):
                scores[method + "_" + eps + "m"] = raw[method]
        prediction[name] = {"native_suffix": view["actions"], "scores": scores}
    return {"uid": posterior["episode"], "step": posterior["t"], "methods": list(scores),
            "reference_projected_pixels": reference_count, "camera": frame,
            "pose_catalog_sha256": digest(args.cameras), "source_array_sha256": posterior["depth_sha256"],
            "inputs": {k: digest(getattr(args, k)) for k in ("source_depth", "source_mask", "actions", "cameras", "posterior")},
            "implementation_sha256": digest(Path(__file__)), "python": platform.python_version(), "numpy": np.__version__,
            "rows": prediction}


def correspondence(scores, outcomes):
    pairs = [(s, t) for s, t in zip(scores, outcomes) if s is not None and t is not None]
    if not pairs:
        return {"paired": 0, "rho": None}
    x, y = zip(*pairs)
    rho = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
    return {"paired": len(pairs), "rho": rho}


def evaluate(args):
    pred = read(args.predictions)
    catalog, drive, surfaces, observed = (read(path) for path in (args.measured, args.drive, args.surface, args.observed))
    require(drive["uid"] == surfaces["uid"] == observed["meta"]["uid"] == pred["uid"], "Episode identity mismatch")
    require(drive["step"] == surfaces["step"] == pred["step"], "Step mismatch")
    require(drive["dataset_sha256"] == observed["meta"]["dataset_hash"], "Dataset mismatch")
    require(catalog["candidate_sha256"] == pred["pose_catalog_sha256"], "Achieved camera catalog association mismatch")
    require(surfaces["ref_catalog_sha256"] == catalog["source_views_sha256"] == observed["source_sha256"]["views/views.json"],
            "Original views were generated in different runs")
    poses, actuations = indexed(catalog["measured"]), indexed(drive["result"])
    actual, semantic = indexed(observed["views"]), indexed(surfaces["records"])
    require(poses.keys() == actuations.keys() == pred["rows"].keys(), "Incomplete evaluation pool")
    ref = semantic["history_" + str(pred["step"])]
    require(ref["official_depth_buffer_sha256"] == pred["source_array_sha256"], "Reference depth mismatch")
    require(ref["input_sha256"] == pred["inputs"]["source_depth"], "Reference archive mismatch")
    target = str(surfaces["instance"])
    output = {}
    for name, p in pred["rows"].items():
        src, pose, control, gt = actual[name], poses[name], actuations[name], semantic[name]
        require(p["native_suffix"] == pose["actions"] == src["actions"] and src["rgb"] == pose["rgb_sha256"],
                "Native action or RGB binding mismatch for " + name)
        require(src["gt_px"].get(target, 0) == gt["target_pixels"], "Semantic endpoint disagreement")
        reached = control["termination"] == "observation_pose_reached"
        if reached:
            require(pose["nominal_position_error_m"] < .01 and pose["nominal_heading_error_deg"] < .1
                    and control["terminal_difference_from_archived_view_m"] < .01, "Reached and archived poses disagree")
        boxes = [box for box in src["accepted"] if box["mask_iou"].get(target, 0) >= .5]
        qwen = src["fresh_qwen_single"]
        output[name] = {"pose_reached": reached, "termination": control["termination"], "action_cost_archive": len(src["actions"]),
                        "controller_commands": control["command_count"], "pose_error_m": pose["nominal_position_error_m"],
                        "camera_error_deg": pose["nominal_heading_error_deg"], "rgb_sha256": src["rgb"],
                        "real_target_pixels": gt["target_pixels"], "new_target_voxels": gt["voxels"]["0.02"]["new_cell_count"],
                        "matched_deployed_detection": int(bool(boxes)), "forced_qwen_answer": qwen,
                        "matched_detection_with_forced_yes": None if qwen is None else int(bool(boxes) and qwen == "yes")}
    primary = [name for name, row in output.items() if row["pose_reached"]]
    ranks = {}
    for method in pred["methods"]:
        scores = {name: row["scores"][method] for name, row in pred["rows"].items()}
        eligible = [name for name in scores if scores[name] is not None]
        order = sorted(eligible, key=lambda name: (-scores[name], len(pred["rows"][name]["native_suffix"]), name))
        if not order:
            raise ValueError("All scores missing for " + method)
        top = order[0]
        tie = [name for name in order if math.isclose(scores[name], scores[top], rel_tol=1e-12, abs_tol=0)]
        ranks[method] = {"all_candidate_order": order, "top_ties": tie, "chosen": top, "chosen_observation": output[top],
                         "undefined": [name for name in scores if scores[name] is None],
                         "achieved_pose_correlations": {k: correspondence([scores[n] for n in primary],
                                                                    [output[n][k] for n in primary])
                             for k in ("real_target_pixels", "new_target_voxels", "matched_deployed_detection")}}
    return {"uid": pred["uid"], "step": pred["step"], "candidate_count": len(output), "pose_reached": len(primary),
            "rows": output, "rankings": ranks, "forced_qwen_coverage": sum(x["forced_qwen_answer"] is not None for x in output.values()),
            "inputs": {k: digest(getattr(args, k)) for k in ("predictions", "measured", "drive", "surface", "observed")},
            "evaluation_units": "One historical, previously examined decision. Spearman correlations are descriptive across distinct reached views only. No independent episodes, confidence intervals, or terminal policy effects."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, inputs, func in (
        ("predict", ("source_depth", "source_mask", "actions", "cameras", "posterior"), predict),
        ("evaluate", ("predictions", "measured", "drive", "surface", "observed"), evaluate),
    ):
        mode = sub.add_parser(name)
        for arg in (*inputs, "out"):
            mode.add_argument("--" + arg.replace("_", "-"), type=Path, required=True)
        mode.set_defaults(func=func)
    args = parser.parse_args()
    write(args.out, args.func(args))


if __name__ == "__main__":
    main()
