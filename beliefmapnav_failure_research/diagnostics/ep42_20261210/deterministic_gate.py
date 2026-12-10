"""Forecast one candidate's geometric gate from a single past depth/mask, then score it separately."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation
from sklearn.cluster import DBSCAN


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def inputs(args):
    """Extract sensor constants and the fixed action pool, omitting observations and poses."""
    config = json.loads(args.perception.read_text(encoding="utf-8"))["depth"]
    manifest = json.loads(args.poses.read_text(encoding="utf-8"))
    cfg = {key:config[key] for key in ("min_depth","max_depth","width","height","hfov","normalize_depth","erosion","focal")}
    plans = [dict(name=r["name"],actions=r["actions"]) for r in manifest if r["step"]==262 and r["actions"]]
    if len(plans)!=15 or len({p["name"] for p in plans})!=15:
        raise ValueError("Expected the registered 15-plan pool")
    write_new(args.output,dict(camera=cfg,plans=plans))


def original_clouds(depth, mask, cfg):
    """Coordinates: x to right, y down, z forward. Background is only an occlusion check."""
    height, width = depth.shape
    if (height, width) != (cfg["height"], cfg["width"]) or mask.shape != depth.shape:
        raise ValueError("Camera and arrays differ in resolution")
    valid = (np.isfinite(depth) & (depth >= cfg["min_depth"]) &
             (depth <= cfg["max_depth"]))
    yy, xx = np.nonzero(valid)
    z = depth[yy, xx]
    all_points = np.column_stack(((xx - width // 2) * z / cfg["focal"],
                                  (yy - height // 2) * z / cfg["focal"], z))
    # OpenCV default erosion uses the maximum border value when eroding.
    eroded = binary_erosion(mask, structure=np.ones((3, 3)), iterations=cfg["erosion"], border_value=1)
    obj = all_points[eroded[yy, xx]]
    rng = np.random.default_rng(0)
    if len(obj) > 5000:
        obj = obj[rng.choice(len(obj), size=5000, replace=False)]
    labels = DBSCAN(eps=.2, min_samples=100).fit_predict(obj)
    nonnoise = labels[labels >= 0]
    if not nonnoise.size:
        raise ValueError("No source candidate cluster")
    return all_points, obj[labels == np.bincount(nonnoise).argmax()]


def ideal_action_pose(actions):
    yaw = 0
    pos = np.zeros(3)
    for action in actions:
        if action == 1:
            pos += .25 * np.array([np.sin(np.deg2rad(yaw)), 0, np.cos(np.deg2rad(yaw))])
        elif action in (2, 3):
            yaw += (-30 if action == 2 else 30)
        else:
            raise ValueError(f"Unexpected native action {action}")
    return pos, ((yaw + 180) % 360) - 180


def project(points, pos, yaw, cfg):
    sine, cosine = np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))
    dx, dy, dz = (points - pos).T
    x, z = cosine * dx - sine * dz, sine * dx + cosine * dz
    height, width = cfg["height"], cfg["width"]
    usable = (z > 1e-6) & (z <= cfg["max_depth"])
    u = np.zeros(len(z), dtype=int)
    v = np.zeros(len(z), dtype=int)
    u[usable] = np.rint(cfg["focal"] * x[usable]/z[usable] + width//2).astype(int)
    v[usable] = np.rint(cfg["focal"] * dy[usable]/z[usable] + height//2).astype(int)
    valid = usable & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return valid, u, v, z


def forecast(name, actions, scene, obj, cfg):
    pos, yaw = ideal_action_pose(actions)
    width, height = cfg["width"], cfg["height"]
    good, x, y, z = project(scene, pos, yaw, cfg)
    z_buffer = np.full(width*height, np.inf)
    np.minimum.at(z_buffer, y[good]*width + x[good], z[good])
    good, x, y, z = project(obj, pos, yaw, cfg)
    visible = np.flatnonzero(good)
    visible = visible[z[visible] <= z_buffer[y[visible]*width+x[visible]] + .03]
    keep = len(visible)/len(obj)
    min_range = ranges_q05 = box = margin = None
    if len(visible):
        radii = np.linalg.norm(obj[visible] - pos, axis=1)
        min_range = float(radii.min())
        ranges_q05 = float(np.quantile(radii, .05))
        box = [int(x[visible].min()), int(y[visible].min()), int(x[visible].max()), int(y[visible].max())]
        margin = float(min(box[0]/width,box[1]/height,(width-1-box[2])/width,(height-1-box[3])/height))
    gate = None if min_range is None else min_range >= 1.0
    return dict(name=name, actions=actions, actions_needed=len(actions), ideal_right_down_forward_m=pos.tolist(),
                yaw_deg_right_positive=yaw, seen_projection_fraction=keep, projected_seen_bbox=box,
                margin_normalized=margin, nearest_visible_seen_point_m=min_range,
                p05_visible_seen_point_m=ranges_q05, predicted_range_gate=gate,
                range_and_half_surface=(gate is True and keep>=.5))


def predict(args):
    plan = json.loads(args.plans.read_text(encoding="utf-8"))
    cfg = plan["camera"]
    with np.load(args.depth, allow_pickle=False) as source:
        depth = source["depth"].squeeze()
    mask = np.asarray(Image.open(args.mask).convert("L")) != 0
    scene, obj = original_clouds(depth, mask, cfg)
    rows = [forecast(p["name"], p["actions"], scene, obj, cfg) for p in plan["plans"]]
    ranked = sorted((r for r in rows if r["range_and_half_surface"]),
                    key=lambda r:(r["actions_needed"], -r["seen_projection_fraction"], r["name"]))
    write_new(args.output, dict(
        uid="p53SfW6mjZe:42", step=262, camera=cfg, input_hashes={f.name:sha(f) for f in (args.depth,args.mask,args.plans)},
        method="Retrospective single-frame deterministic geometry. No labels, future frames, semantic targets, map, oracle path or post-action poses enter ranking. Unknown occluders and blocked movements unmodelled.",
        rule="Minimum predicted 3-D camera distance from visible measured points >=1 m, at least half of original clustered points projected in frame and not occluded by already-seen geometry. Among eligible plans minimize native actions, then maximize retained fraction.",
        point_filter="Mask eroded five iterations as in deployment. Measured in-range axial depths, deterministic seed-0 draw capped at 5000, DBSCAN(0.2 m,100), largest cluster. 3 cm image-space z buffer tolerance; reproduced surface only. Number of visible sparse points is not an expected detector probability.",
        source_mask_pixels=int(mask.sum()), known_scene_points=len(scene), source_cluster_points=len(obj),
        origin=forecast("origin",[],scene,obj,cfg), rankings=[r["name"] for r in ranked], forecasts=rows))


def compare(args):
    pred = json.loads(args.predictions.read_text(encoding="utf-8"))
    actual = json.loads(args.perception.read_text(encoding="utf-8"))["results"]
    by_name = {r["name"]:r for r in actual}
    rows = []
    for p in pred["forecasts"]:
        candidates = [a for a in by_name[p["name"]]["admissions"]
                      if a["mask_iou"].get("561",0) >= .5]
        trials = [t for a in candidates for t in a["trials"]]
        distances = [t["closest_3d_m"] for t in trials if t["closest_3d_m"] is not None]
        passed = [t["map_return"]=="stored" for t in trials]
        gate = bool(all(passed)) if passed and len(set(passed))==1 else None
        paired=(gate is not None and p["predicted_range_gate"] is not None)
        rows.append(dict(name=p["name"], predicted_range_gate=p["predicted_range_gate"],
                         predicted_eligible=p["range_and_half_surface"], matched_561_masks=len(candidates),
                         actual_min_distance_interval_m=[min(distances), max(distances)] if distances else None,
                         actual_inner_gate_if_accepted=gate, seeds_pass=sum(passed), seeds_tested=len(trials),
                         actual_policy_admits_if_vqa_yes=any(t["policy_admissible_if_vqa_yes"] for t in trials),
                         comparable_inner_gate=paired, agreement=(p["predicted_range_gate"]==gate if paired else None)))
    by_name = {r["name"]:r for r in rows}
    write_new(args.output, dict(
        prediction_file_sha256=sha(args.predictions), actual_file_sha256=sha(args.perception),
        semantics="After predictions written, use true-instance mask IoU >=0.50 only for identifying measured candidate. No retained matching detection means no measured inner gate. Outer acceptance assumes VQA yes.",
        ranks=pred["rankings"], selected_measured=by_name[pred["rankings"][0]] if pred["rankings"] else None,
        geometry_correct=sum(r["agreement"] is True for r in rows),
        geometry_comparable=sum(r["comparable_inner_gate"] for r in rows), all_plans=len(rows), measured=rows))


def explain(args):
    """Offline only: check whether the actual nearest point could have been seen at the fork."""
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    measured = json.loads(args.perception.read_text(encoding="utf-8"))
    poses = {p["name"]:p for p in json.loads(args.poses.read_text(encoding="utf-8"))}
    fork = poses["history_262"]
    original = np.asarray(fork["camera_position"])
    def rotation(p):
        w, x, y, z = p["camera_wxyz"]
        return Rotation.from_quat([x,y,z,w])
    cfg = measured["depth"]
    width, height, focal = cfg["width"], cfg["height"], cfg["focal"]
    out = []
    plan_set = {r["name"]:r for r in predictions["forecasts"]}
    for view in measured["results"]:
        name = view["name"]
        if name not in plan_set:
            continue
        matches = [a for a in view["admissions"] if a["mask_iou"].get("561", 0) >= .5]
        if not matches:
            continue
        pose = poses[name]
        data_path = args.arrays / (name + ".npz")
        with np.load(data_path, allow_pickle=False) as arrays:
            labels = arrays["labels"].squeeze()
            depth = arrays["depth"].squeeze()
        trials = []
        for adm in matches:
            for tr in adm["trials"]:
                if tr["closest_point_camera"] is None:
                    continue
                forward, left, up = tr["closest_point_camera"]
                u = round(width//2 - left*focal/forward)
                v = round(height//2 - up*focal/forward)
                if not (0<=u<width and 0<=v<height):
                    raise ValueError("Actual point projects outside its source frame")
                # Deployed cloud basis is (forward,left,up); Habitat uses right,up,back.
                world = rotation(pose).apply([-left,up,-forward]) + pose["camera_position"]
                x, y, z_back = rotation(fork).inv().apply(world - original)
                z = -z_back
                origin_xy = None
                status = "behind_fork_camera"
                if z>0:
                    origin_xy = [float(width//2 + focal*x/z), float(height//2 - focal*y/z)]
                    status = ("in_fork_frustum" if 0<=origin_xy[0]<width and 0<=origin_xy[1]<height
                              else "out_of_fork_frustum")
                trials.append(dict(seed=tr["seed"], closest_range_m=tr["closest_3d_m"],
                                   actual_frame_xy=[u,v], actual_pixel_legal_id=int(labels[v,u]),
                                   actual_pixel_axial_depth_residual_m=abs(float(depth[v,u])-forward),
                                   fork_axial_depth_m=float(z), fork_projection_xy=origin_xy,
                                   fork_visibility=status))
        ideal_delta=plan_set[name]["ideal_right_down_forward_m"]
        out.append(dict(name=name, proposed_translation_m=float(np.linalg.norm(ideal_delta)),
                        actual_translation_m=pose["translation"], trials=trials, arrays_sha256=sha(data_path)))
    write_new(args.output, dict(
        purpose="Diagnostic using actual branch poses/depth/labels after forecasts were saved. Shows whether gate-controlling measured points were even in the original camera frustum. In-frame alone would not establish visibility.",
        source_hashes={p.name:sha(p) for p in (args.predictions,args.perception,args.poses)}, views=out))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    cmd=ap.add_subparsers(dest="mode", required=True)
    ip=cmd.add_parser("inputs")
    for arg in ("perception","poses","output"):
        ip.add_argument("--"+arg, type=Path, required=True)
    pr=cmd.add_parser("predict")
    for arg in ("depth","mask","plans","output"):
        pr.add_argument("--"+arg, type=Path, required=True)
    ev=cmd.add_parser("compare")
    for arg in ("predictions","perception","output"):
        ev.add_argument("--"+arg, type=Path, required=True)
    ex=cmd.add_parser("explain")
    for arg in ("predictions","perception","poses","arrays","output"):
        ex.add_argument("--"+arg, type=Path, required=True)
    args=ap.parse_args()
    {"inputs":inputs,"predict":predict,"compare":compare,"explain":explain}[args.mode](args)
