"""Probe frozen couch views against the deployed detector and object-map gates.

Usage: services_probe.py FRAME_DIRECTORY NEW_OUTPUT [--yolo-port ...]
FRAME_DIRECTORY contains views.json, NAME.png (RGB) and NAME.npz (metric
depth, legal-instance labels). Labels measure box/mask overlap only.
"""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import sys


RESEARCH = Path("/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research")
DEPLOYED = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def write_image(path, data):
    import cv2
    if not cv2.imwrite(str(path), data):
        raise OSError(f"Could not write {path}")


def policy_offset(path):
    import cv2
    import numpy as np
    tree = ast.parse(path.read_text())
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "BaseObjectNavPolicy")
    fn = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "too_offset")
    scope = dict(cv2=cv2, np=np)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["too_offset"]


def box_records(raw, cutoff, labels):
    import numpy as np
    h, w = labels.shape
    records = []
    if len({len(raw[k]) for k in ("boxes", "logits", "phrases")}) != 1:
        raise ValueError("Malformed detector response")
    for box, score, phrase in zip(raw["boxes"], raw["logits"], raw["phrases"]):
        if phrase != "couch":
            continue
        xyxy = (np.asarray(box, dtype=float) * [w, h, w, h]).tolist()
        x, y, r, b = np.rint(xyxy).astype(int)
        ious = {}
        for sid in np.unique(labels[labels != 0]):
            yy, xx = np.where(labels == sid)
            left, top, right, bottom = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
            inter = max(0, min(right, r) - max(left, x)) * max(0, min(bottom, b) - max(top, y))
            union = (right-left)*(bottom-top) + (r-x)*(b-y) - inter
            ious[int(sid)] = float(inter/union) if union else 0.0
        records.append(dict(score=float(score), xyxy=xyxy, kept=float(score) >= cutoff,
                            class_name=phrase, box_instance_ious=ious))
    return records


def condition_cloud(processed, mask, depth_cfg, offset):
    """Reset an empty deployed map per seed. Observe the cloud *inside* its update_map call."""
    import numpy as np
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from vlfm.utils.geometry_utils import get_fov
    low, high, fx = (depth_cfg[k] for k in ("min_depth", "max_depth", "focal"))
    tf = np.eye(4)
    trials = []
    for seed in range(5):
        np.random.seed(seed)
        mapper = ObjectPointCloudMap(depth_cfg["erosion"])
        mapper.reset()
        info = {}
        extract = mapper._extract_object_cloud

        def observe_extraction(*args):
            local = extract(*args)
            info["extracted_points"] = len(local)
            info["closest_3d_m"] = None
            info["closest_point_camera"] = None
            if len(local):
                nearest = mapper._get_closest_point(local, np.zeros(3))[:3]
                info["closest_3d_m"] = float(np.linalg.norm(nearest))
                info["closest_point_camera"] = nearest.tolist()
            return local

        mapper._extract_object_cloud = observe_extraction
        # Explicit conditional admission: even if the outer policy offset gate blocked
        # this mask, this isolated call reveals the *separate* inner write outcome.
        mapper.update_map("couch", processed, mask, tf, low, high, fx, fx)
        stored = len(mapper.clouds.get("couch", ()))
        if not info["extracted_points"]:
            reason = "no_cluster"
        elif info["closest_3d_m"] < 1.0:
            reason = "non_toilet_closer_than_1m"
        else:
            reason = "stored"
        if (reason == "stored") != bool(stored):
            raise RuntimeError(f"Instrumented outcome disagrees with deployed mapper: {info}")
        mapper.update_explored(tf, high, get_fov(fx, depth_cfg["width"]))
        target = mapper.get_best_object("couch", np.zeros(2)) if mapper.has_object("couch") else None
        trials.append(dict(seed=seed, **info, map_return=reason, stored_pre_clear=stored,
                           stored_after_clear=len(mapper.clouds.get("couch", ())),
                           policy_admissible_if_vqa_yes=not offset and target is not None,
                           conditional_goal_camera_xy=None if target is None else target.tolist()))
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=RESEARCH)
    parser.add_argument("--deployed", type=Path, default=DEPLOYED)
    parser.add_argument("--yolo-port", type=int, default=16684)
    parser.add_argument("--sam-port", type=int, default=16683)
    parser.add_argument("--dino-port", type=int, default=14181)
    args = parser.parse_args()
    config_root = args.root / "experiments/aa_wave1_20261203_01"
    hist = json.loads((config_root/"arms/ep83_A0/historical_runtime.json").read_text())
    scripts = args.root / "checkout/beliefmapnav_failure_research/scripts"
    sys.path[:] = [str(args.deployed), str(scripts), *[s for s in hist["paths"] if s]]

    import cv2
    import numpy as np
    import requests
    from depth_camera_filtering import filter_depth
    from runtime_summary import extract_config
    from vlfm.vlm import server_wrapper as wire
    from vlfm.mapping import object_point_cloud_map as cloud
    from vlfm.vlm.detections import ObjectDetections

    policy = args.deployed/"vlfm/policy/base_objectnav_policy.py"
    source_checks = {policy: "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d",
                     Path(wire.__file__): "cbc78100fa58fa0bafeb281d7423d4f53d8da7be406e9d9249fe51d0cf2ed528",
                     Path(cloud.__file__): "28640b5c2193419cba994608d833a1f5e11d120c42642dd45d89edcf92e81066"}
    for path, expected in source_checks.items():
        if sha(path) != expected:
            raise ValueError(f"Deployed source mismatch: {path}")
    offset = policy_offset(policy)
    with (args.root/"data/episode_master_index.csv").open(encoding="utf-8-sig") as f:
        index = next(r for r in csv.DictReader(f) if r["episode_uid"] == "p53SfW6mjZe:42")
    stderr = Path(index["provenance_path"]).with_name("stderr.log")
    cfg, _ = extract_config(stderr)
    prefix = "habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    depth_cfg = {k:cfg[prefix+k] for k in ("min_depth","max_depth","width","height","hfov","normalize_depth")}
    if not depth_cfg["normalize_depth"]:
        raise ValueError("Unexpected baseline depth encoding")
    depth_cfg["erosion"] = cfg["habitat_baselines.rl.policy.object_map_erosion_size"]
    depth_cfg["focal"] = float(depth_cfg["width"]/(2*np.tan(np.deg2rad(depth_cfg["hfov"])/2)))
    manifest = args.frames/"views.json"
    views = json.loads(manifest.read_text())
    names = [r["name"] for r in views]
    if not names or len(set(names)) != len(names) or not all(re.fullmatch(r"[\w.-]+", s) and s not in (".","..") for s in names):
        raise ValueError("Empty manifest, duplicate or invalid view names")
    args.output.mkdir(parents=True, exist_ok=False)
    urls = {key:f"http://127.0.0.1:{port}/{key}" for key,port in
            (("yolov7", args.yolo_port), ("mobile_sam", args.sam_port), ("gdino", args.dino_port))}
    session = requests.Session()
    session.trust_env = False

    def request(name, **payload):
        response = session.post(urls[name], json=payload, timeout=(4, 60), allow_redirects=False)
        response.raise_for_status()
        return response.json()

    def detect(name, rgb, encoded):
        payload = {"image":encoded}
        if name == "gdino":
            payload["caption"] = "couch"
        raw = request(name, **payload)
        return ObjectDetections.from_json(raw, image_source=rgb).to_json()

    def segment(encoded, xyxy, shape):
        raw = request("mobile_sam", image=encoded, bbox=xyxy)
        return wire.str_to_bool_arr(raw["cropped_mask"], shape)

    def draw(image, mask, color):
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        return cv2.drawContours(image, contours, -1, color, 2)

    results = []
    with session, (args.output/"observations.jsonl").open("x") as stream:
        for view in views:
            name = view["name"]
            png = args.frames/(name+".png")
            rgb = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
            if view["rgb_sha256"] not in (digest(rgb.tobytes()), sha(png)):
                raise ValueError(f"Unmatched RGB checksum: {name}")
            with np.load(args.frames/(name+".npz"), allow_pickle=False) as arrays:
                depth = np.asarray(arrays["depth"]).squeeze()
                labels = np.asarray(arrays["labels"]).squeeze()
            if depth.shape != (depth_cfg["height"],depth_cfg["width"]) or labels.shape != depth.shape or rgb.shape[:2] != depth.shape:
                raise ValueError(f"Unexpected depth/label shape in {name}")
            low, high = depth_cfg["min_depth"], depth_cfg["max_depth"]
            processed = filter_depth((depth.clip(low,high)-low)/(high-low), blur_type=None)
            encoded = wire.image_to_str(rgb, quality=90)
            yolo = box_records(detect("yolov7", rgb, encoded), .80, labels)
            kept = [b for b in yolo if b["kept"]]
            source = "yolov7"
            fallback = None
            if not kept:
                source = "gdino"
                fallback = box_records(detect("gdino", rgb, encoded), .40, labels)
                kept = [b for b in fallback if b["kept"]]
            record = dict(name=name, rgb_sha256=digest(rgb.tobytes()), png_sha256=sha(png),
                          depth_sha256=digest(depth.tobytes()), wire_sha256=digest(encoded.encode()),
                          gt_pixels={int(i):int((labels==i).sum()) for i in np.unique(labels) if i},
                          yolo_boxes=yolo, fallback_boxes=fallback, source=source, admissions=[])
            if kept and np.all(processed == 1):
                raise RuntimeError(f"Deployed monocular depth fallback needed for {name}")
            if len(kept) in (2,3):
                multi = rgb.copy()
                for box,color in zip(kept, [(255,0,0),(0,255,0),(0,0,255)]):
                    mask = segment(wire.image_to_str(multi,quality=90), box["xyxy"], depth.shape)
                    multi = draw(multi, mask, color)
                multi_path = args.output/(name+"_multi.png")
                write_image(multi_path, cv2.cvtColor(multi,cv2.COLOR_RGB2BGR))
                record["multi_choice_annotation_if_triggered"] = multi_path.name
            for k, box in enumerate(kept):
                mask = segment(encoded, box["xyxy"], depth.shape)
                clipped = bool(offset(None,mask))
                ann = draw(rgb.copy(), mask, (255,0,0))
                stem = f"{name}_{source}_{k}"
                mask_path, ann_path = args.output/(stem+"_mask.png"), args.output/(stem+"_annotation.png")
                write_image(mask_path, (mask != 0).astype(np.uint8)*255)
                write_image(ann_path, cv2.cvtColor(ann, cv2.COLOR_RGB2BGR))
                ious = {}
                for idx in record["gt_pixels"]:
                    inter = np.count_nonzero((labels == idx) & (mask != 0))
                    union = np.count_nonzero((labels == idx) | (mask != 0))
                    ious[idx] = float(inter/union)
                record["admissions"].append(dict(index=k, **box, mask=mask_path.name,
                    mask_sha256=digest(mask.tobytes()), annotation=ann_path.name,
                    mask_pixels=int(np.count_nonzero(mask)), mask_iou=ious,
                    mask_rect=cv2.boundingRect(mask), policy_too_offset=clipped,
                    trials=condition_cloud(processed,mask,depth_cfg,clipped)))
            stream.write(json.dumps(record, allow_nan=False)+"\n")
            stream.flush()
            results.append(record)
            print(name,source,len(kept),flush=True)
    out = dict(uid=index["episode_uid"], script_sha256=sha(Path(__file__)), manifest_sha256=sha(manifest),
               urls=urls, config=str(stderr), depth=depth_cfg, source_checks={str(k):v for k,v in source_checks.items()},
               semantics="Each accepted box is tested separately assuming selected and VQA yes. Identity camera transform preserves rigid 3-D camera distances. Gate outcomes use predicted mask; ground truth only scores overlap.",
               results=results)
    with (args.output/"results.json").open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
