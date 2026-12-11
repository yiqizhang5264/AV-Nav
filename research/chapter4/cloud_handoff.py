"""Replay an empty native object map on every physically reached, verified strong top mask."""
import argparse
import ast
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap
import time

import cv2
import numpy as np
from source_pair import HIST, POLICY, digest, save


COHORTS = {
    "fit288": ("f288", "fit288_complete_verifier.json"),
    "dev60": ("g60", "fresh60_complete_verifier.json"),
    "new407": ("h407", "prospective40701/evaluation.json"),
}
NATIVE_SHA = "28640b5c2193419cba994608d833a1f5e11d120c42642dd45d89edcf92e81066"
POLICY_SHA = "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d"
ALIASES = {"sofa": "couch", "tv_monitor": "tv", "plant": "potted plant",
           "bed": "bed", "chair": "chair", "toilet": "toilet"}


def native_methods():
    sys.path[:0] = [str(POLICY), *filter(None, json.loads(HIST.read_text())["paths"])]
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from vlfm.utils.geometry_utils import get_fov
    from depth_camera_filtering import filter_depth
    actual = ObjectPointCloudMap.update_map
    policy = POLICY / "vlfm/policy/base_objectnav_policy.py"
    if digest(Path(inspect.getfile(actual))) != NATIVE_SHA or digest(policy) != POLICY_SHA:
        raise ValueError("Native admission sources changed")
    tree = ast.parse(policy.read_text())
    cls, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BaseObjectNavPolicy"]
    outer, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "too_offset"]
    scope = dict(cv2=cv2, np=np)
    exec(compile(ast.Module(body=[outer], type_ignores=[]), str(policy), "exec"), scope)
    tree = ast.parse(textwrap.dedent(inspect.getsource(actual)))
    gate, = [n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == "dist < 1.0"]
    if len(gate.body) != 1 or not isinstance(gate.body[0], ast.Return) or gate.orelse:
        raise ValueError("Unexpected one-metre gate")
    gate.body = [ast.Pass()]
    env = actual.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree), "<one-gate-ablation>", "exec"), env)
    return ObjectPointCloudMap, actual, env["update_map"], scope["too_offset"], get_fov, filter_depth


def describe_point(point, raw, focal):
    depth, left, up = (float(x) for x in point[:3])
    h, w = raw.shape
    u, v = w//2 - focal*left/depth, h//2 - focal*up/depth
    x, y = round(u), round(v)
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError("Returned cloud point projects outside source observation")
    return dict(camera_uv=[u, v], camera_z_m=depth, camera_xyz=[depth, left, up],
                raw_depth_m=float(raw[y, x]) if np.isfinite(raw[y, x]) else None)


def replay(mapper_class, update, name, processed, mask, raw, focal, fov, seed, outer):
    result = dict(goal=None, closest_m=None, extracted_points=None, before_clear=0, after_clear=0)
    if outer:
        return dict(result, reason="outer_mask_offset")
    mapper = mapper_class(5)
    mapper.reset()
    np.random.seed(seed)
    original_closest = mapper._get_closest_point
    original_extract = mapper._extract_object_cloud
    def capture_extraction(*args):
        cloud = original_extract(*args)
        result["extracted_points"] = len(cloud)
        return cloud
    def capture_closest(cloud, position):
        point = original_closest(cloud, position)
        if len(position) == 3:
            result["closest_m"] = float(np.linalg.norm(point[:3] - position))
        else:
            result["goal"] = describe_point(point, raw, focal)
        return point
    mapper._extract_object_cloud = capture_extraction
    mapper._get_closest_point = capture_closest
    tf = np.eye(4)
    update(mapper, name, processed, mask, tf, .5, 5., focal, focal)
    result["before_clear"] = len(mapper.clouds.get(name, ()))
    mapper.update_explored(tf, 5., fov)
    result["after_clear"] = len(mapper.clouds.get(name, ()))
    if mapper.has_object(name):
        xy = mapper.get_best_object(name, np.zeros(2))
        if not np.allclose(xy, result["goal"]["camera_xyz"][:2]):
            raise ValueError("Recorded a different navigation target")
        result["reason"] = "goal_returned"
    elif not result["extracted_points"]:
        result["reason"] = "no_cluster"
    elif not result["before_clear"]:
        if name == "toilet" or result["closest_m"] >= 1.:
            raise ValueError("Unexpected native map write rejection")
        result["reason"] = "non_toilet_near"
    else:
        result["reason"] = "cleared"
    return result


def run(runs, fold, out):
    suffix, evaluation = COHORTS[fold]
    src = runs/("ch4_source_views_20261211_" + suffix)
    labels_path = runs/"ch4_live_20261211_a"/evaluation
    doc = json.loads(labels_path.read_text())
    source_sha = digest(src/"outcomes.jsonl")
    if source_sha != doc.get("source_sha", doc.get("endpoint_file_sha")):
        raise ValueError("Verifier and source differ")
    labels = (doc["labels"] if "labels" in doc else
              {x["row_sha256"]: x["labels"] for x in doc["records"] if x["acquired"]})
    mapper, native, changed, offset, get_fov, filter_depth = native_methods()
    focal = float(320 / np.tan(np.deg2rad(79 / 2)))
    fov = get_fov(focal, 640)
    out.mkdir(exist_ok=False, parents=True)
    save(out/"protocol.json", dict(source_sha=source_sha, verifier_sha=digest(labels_path),
         code_sha=digest(Path(__file__)), native_sha=NATIVE_SHA, policy_sha=POLICY_SHA,
         population="All achieved >=0.80 top masks with an actual contour review; condition on the top mask being selected, an empty map, level camera and an accepting review. Rejected reviews are negative controls.",
         counterfactual="Only suppress native near-distance return. Retain the outer offset gate and native clearance. Compare shared NumPy seeds 0,1,2. No change to live policy.",
         depth_m=[.5, 5.], width=640, height=480, hfov=79, erosion=5, focal=focal))
    counts = Counter()
    first = time.monotonic()
    with (out/"endpoints.jsonl").open("x") as stream:
        for row in map(json.loads, (src/"outcomes.jsonl").open()):
            counts["registered"] += 1
            if not row["acquired"]:
                continue
            uid = row["row_sha256"]
            for arm, branch in row["branches"].items():
                review = labels[uid][arm]
                if not review["measured_review"]:
                    continue
                top = branch["detections"][0]
                if not branch["achieved"] or top["confidence"] < .8:
                    raise ValueError("Unexpected reviewed branch")
                data_path = src/f'{row["scene"]}_{row["row_index"]}'/(arm+".npz")
                with np.load(data_path, allow_pickle=False) as z:
                    raw = z["depth"]
                    mask = z["predicted_mask"].astype("uint8")
                if raw.shape != (480,640) or mask.shape != raw.shape or hashlib.sha256(raw.tobytes()).hexdigest() != branch["depth_sha256"]:
                    raise ValueError("RGB-D capture identity mismatch")
                processed = filter_depth((raw.clip(.5,5.)-.5)/4.5, blur_type=None)
                outer = bool(offset(None, mask))
                trials = []
                needs_inferred_depth = bool(np.array_equal(processed, np.ones_like(processed)))
                for seed in (() if needs_inferred_depth else (0,1,2)):
                    params = (ALIASES[row["category"]], processed, mask, raw, focal, fov, seed, outer)
                    baseline = replay(mapper, native, *params)
                    # The original control path is identical unless that specific early return executed.
                    bypass = replay(mapper, changed, *params) if baseline["reason"] == "non_toilet_near" else baseline
                    trials.append(dict(seed=seed, native=baseline, without_near_gate=bypass))
                result = {k: row[k] for k in ("row_sha256", "row_index", "scene", "category")}
                result.update(fold=fold, arm=arm, review=review["measured_review"], original_endpoint=review["endpoint"],
                              top_gt=top["gt"], score=top["confidence"], top_boxes=len(branch["detections"]),
                              request_sha=review["request_sha"], metric_sha=branch["depth_sha256"],
                              rgb_sha256=branch["rgb_sha256"], mask_sha=hashlib.sha256(mask.astype(bool).tobytes()).hexdigest(),
                              action_count=len(branch["commands"]), outer_offset=outer,
                              needs_inferred_depth=needs_inferred_depth, trials=trials)
                stream.write(json.dumps(result, allow_nan=False)+"\n")
                stream.flush()
                counts["views"] += 1
                counts["review_"+review["measured_review"]] += 1
    save(out/"completed.json", dict(counts=dict(counts), elapsed_s=time.monotonic()-first,
         output_sha=digest(out/"endpoints.jsonl")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("fold",choices=COHORTS)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    run(a.runs, a.fold, a.out)
