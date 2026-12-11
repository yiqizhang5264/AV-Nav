"""Audit virtual ground-view hits using only the original mask and optical depth."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


LABELS = ("out_of_view", "unknown_depth", "free_mask", "free_nonmask", "same_mask", "same_nonmask", "behind_mask", "behind_nonmask")
METRICS = ("original_mean", "original_per_ray", "depth_mean", "depth_per_ray", "association_mean", "association_per_ray")


def project(points, transform, depth, mask):
    scale = transform["scale_per_m"]
    eye = np.asarray(transform["original_camera_world_m"])
    qw, qx, qy, qz = transform["original_camera_wxyz"]
    rot = Rotation.from_quat([qx, qy, qz, qw])
    local = rot.inv().apply(points / scale + transform["center_world_m"] - eye)
    z = -local[:, 2]
    height, width = mask.shape
    focal = width / (2 * np.tan(np.deg2rad(transform["hfov"]) / 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        u = width / 2 + focal * local[:, 0] / z
        v = height / 2 - focal * local[:, 1] / z
    inside = (z > 0) & (u >= 0) & (v >= 0) & (u < width) & (v < height)
    row, col = v[inside].astype(int), u[inside].astype(int)
    observed_depth = np.full(len(z), np.nan)
    observed_depth[inside] = depth[row, col]
    observed_mask = np.zeros(len(z), dtype=bool)
    observed_mask[inside] = mask[row, col]
    return z, inside, observed_depth, observed_mask, row, col


def categories(z, inside, observed, mask, tolerance):
    codes = np.zeros(len(z), dtype=np.int8)
    codes[inside] = 1
    valid = inside & np.isfinite(observed) & (observed > 0)
    for code, test in ((2, z < observed - tolerance),
                       (4, np.abs(z - observed) <= tolerance),
                       (6, z > observed + tolerance)):
        codes[valid & test & mask] = code
        codes[valid & test & ~mask] = code + 1
    return codes


def evaluate(args):
    tr = json.loads((args.gp / "transform.json").read_bytes())
    mask_file = args.source / "perception/history_262_yolov7_0_mask.png"
    with np.load(args.source / "views/history_262.npz") as f:
        depth = f["depth"]
    mask = np.asarray(Image.open(mask_file).convert("L")) > 0
    assert hashlib.sha256(depth.tobytes()).hexdigest() == tr["depth_sha256"]
    assert hashlib.sha256(mask_file.read_bytes()).hexdigest() == tr["mask_png_sha256"]
    with np.load(args.gp / "input.npz") as f:
        current = f["points"]
        z, inside, depths, source_mask, row, col = project(current, tr, depth, mask)
        assert np.array_equal(row, f["row"]) and np.array_equal(col, f["col"])
        assert inside.all() and source_mask.all() and np.max(np.abs(depths-z)) < 1e-5
    tree = cKDTree(current)
    cameras = json.loads((args.scans / "cameras.json").read_bytes())
    official_ranks = json.loads((args.scans / "geometry_ranks.json").read_bytes())
    official = {r["name"]:r for r in official_ranks["groups"]["ground"]}
    thresholds = (.02, .05, .10)
    rows = {eps:{} for eps in thresholds}
    for s in range(16):
        file = args.scans / f"scan_{s:02d}.npz"
        with np.load(file) as data:
            pts, offsets = data["points"], data["offsets"]
            names = data["names"].tolist()
        assert [c["name"] for c in cameras] == names
        for i in range(120, len(names)):
            name, camera = names[i], cameras[i]
            assert name == camera["name"]
            eye = np.array(camera["eye_std"]) / tr["scale_per_m"] + tr["center_world_m"]
            same_eye = np.linalg.norm(eye - tr["original_camera_world_m"]) < 1e-5
            p = pts[offsets[i]:offsets[i+1]]
            z, inside, depths, source_mask, _, _ = project(p,tr,depth,mask)
            rng = np.random.default_rng([0,s,i])
            dist2 = tree.query(p + .01*rng.standard_normal(p.shape))[0]**2
            expected = official[name]["samples"][s]
            assert (not len(p) and expected is None) or abs(float(np.mean(dist2))-expected) < 1e-8
            for eps in thresholds:
                entry = rows[eps].setdefault(name,dict(counts=Counter(), weights=Counter(), scores={key:[] for key in METRICS}))
                codes = categories(z,inside,depths,source_mask,eps)
                for code,label in enumerate(LABELS):
                    selected = codes == code
                    entry["counts"][label] += int(selected.sum())
                    entry["weights"][label] += float(dist2[selected].sum())
                possible = ~np.isin(codes, [2,3])
                if same_eye:
                    possible &= ~np.isin(codes, [6,7])
                associated = possible & (codes!=5)
                masks = [np.ones(len(p), dtype=bool), possible, associated]
                for index, selection in enumerate(masks):
                    n = int(selection.sum())
                    rays = camera["width"] * camera["height"]
                    total = float(dist2[selection].sum())
                    entry["scores"][METRICS[2*index]].append(total/n if n else None)
                    entry["scores"][METRICS[2*index+1]].append(total/rays)
    result = {}
    for eps, views in rows.items():
        for entry in views.values():
            entry["scores"] = {key:None if None in samples else float(np.mean(samples)) for key,samples in entry["scores"].items()}
        result[str(eps)] = dict(views=views, ranks={
            k: sorted([name for name,val in views.items() if val["scores"][k] is not None],
                      key=lambda name:-views[name]["scores"][k]) for k in METRICS})
    return dict(episode="p53SfW6mjZe:42",t=262,current_points=len(current),samples=16,
                camera_axes="world Y up, negative camera Z forward; pinhole nearest-pixel lookup",
                input_sha256=tr["input_file_sha256"],depth_sha256=tr["depth_sha256"],mask_sha256=tr["mask_png_sha256"],
                classification=list(LABELS),
                convention="Only pure-yaw candidates share the source eye. Behind observed first depth is invisible there; for translated views it is unknown. Outside the original frustum is always retained. association additionally withholds contact with current nonmask pixels as a sensitivity to the predicted mask, not semantic truth. Per-ray scores count no hits as zero; a per-hit mean is undefined for an empty scan.",
                thresholds_m=result)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","gp","scans","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    result=evaluate(args)
    with args.output.open("x",encoding="utf-8") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
