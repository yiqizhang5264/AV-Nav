"""Causal category size prior, local FLU axes measured from the current masked depth."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


ALIAS = {"sofa": "couch", "tv_monitor": "tv", "tv monitor": "tv", "television": "tv",
         "potted plant": "plant", "potted_plant": "plant", "tv/monitor": "tv"}
HINT = {"bed": "mattress and bed frame, single or double",
        "couch": "seat and frame, include arms but exclude detached furniture",
        "chair": "seat, base and back, allow armless designs",
        "toilet": "bowl, base and tank if present",
        "plant": "pot and crown, possibly on a stand, no defined front",
        "tv": "screen housing, possibly wall mounted, exclude cabinet and wall"}
FOCAL = 320 / math.tan(math.radians(39.5))


def save(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, default=lambda x: x.tolist())


def measure(meta, depth, mask):
    label = str(meta["target"]).lower().strip().split("|")[0].strip()
    label = ALIAS.get(label, label)
    if label not in HINT:
        raise ValueError("unsupported_category")
    if mask.shape != (480, 640) or depth.shape != mask.shape:
        raise ValueError("unaligned_camera")
    box = np.asarray(meta["box_xyxy"], float)
    if box.shape != (4,) or not (0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 480):
        raise ValueError("invalid_pixel_box")
    v, u = np.where(mask & np.isfinite(depth) & (depth > .5) & (depth < 5.))
    m = dict(class_name=label, score=float(meta["score"]), box_xyxy=box.tolist(),
             image_shape=[640, 480], focal_px=FOCAL, height=.88, HFOV=79., depth_range=[.5, 5],
             frame="current camera foot, F forward L left U up, metres", floor_z_m=0.,
             mask_pixels=int(mask.sum()), valid_depth_count=len(u),
             edge_contact_pixels=dict(left=int(mask[:, 0].sum()), right=int(mask[:, -1].sum()),
                                      top=int(mask[0].sum()), bottom=int(mask[-1].sum())))
    if len(u) < 24:
        return dict(m, status="insufficient_depth")
    z = depth[v, u].astype(float)
    pts = np.c_[z, (319.5-u)*z/FOCAL, .88+(239.5-v)*z/FOCAL]
    # Keep the contiguous depth mode containing the median. Do not bridge a large air gap.
    s = np.sort(z)
    modes = np.split(s, np.where(np.diff(s) > .10)[0]+1)
    group = next(a for a in modes if a[0] <= s[len(s)//2] <= a[-1])
    p = pts[(z >= group[0]) & (z <= group[-1])]
    m.update(robust_count=len(p), raw_span_forward_left_up=np.ptp(pts, axis=0),
             depth_support=len(p)/m["mask_pixels"])
    if len(p) < 24 or len(p)*2 < len(z):
        return dict(m, status="ambiguous_depth")
    visible = np.median(p, axis=0)
    values, axes = np.linalg.eigh(np.cov(p[:, :2].T))
    if values[-1] < 1e-6:
        return dict(m, status="degenerate_support")
    ratio = max(0., float(1-values[0]/values[-1]))
    e = axes[:, -1]
    if e[0] < 0:
        e = -e
    n = np.array([e[1], -e[0]])
    if n @ visible[:2] > 0:
        n = -n
    local = np.c_[p[:, :2]@e, p[:, :2]@n, p[:, 2]]
    lo, hi = np.quantile(local, [.005, .995], axis=0)
    du = FOCAL*(visible[1]*e[0]-visible[0]*e[1])/visible[0]**2
    return dict(m, status="measured", supported_tangent_FL=e, front_normal_toward_camera_FL=n,
                robust_bounds_along_tangent_front_up=[lo, hi], robust_span_length_depth_height=hi-lo,
                visible_center_FLU=visible, robust_top_z_m=hi[2], tangent_px_per_m=du,
                horizontal_anisotropy=ratio, axis_reliable=ratio >= .35 and label != "plant",
                caution="Local surface axes only. Facing sign is conventional, not semantic.")


def prompt(m):
    return f"""Estimate plausible complete size of the marked candidate if it is {m['class_name']}
({HINT[m['class_name']]}). First image is earlier scene context, second current RGB,
third the same current RGB with mask outline. Do not infer identity or location from history.
Return one JSON object. length_m along measured tangent, depth_m along normal and height_m
from object bottom to top, each [lower,mode,upper] in metres with positive increasing bounds.
Consider partial support, contamination and occlusion. Do not use floor height as object height.
missing_toward = LOW, HIGH, BOTH, NONE or UNKNOWN for unseen extent along tangent.
Positive tangent moves right if tangent_px_per_m is positive, left otherwise.
partial is boolean. size_confidence is numeric 0 to 1. Include uncertainty as a short string.
Do not predict pose or a navigation action. Geometry:
""" + json.dumps(m, allow_nan=False, default=lambda a: a.tolist())


def fuse(m, answer):
    intervals = np.array([answer[k+"_m"] for k in ("length", "depth", "height")], float)
    if (intervals.shape != (3, 3) or not np.isfinite(intervals).all() or
            intervals.min() <= 0 or np.any(np.diff(intervals, axis=1) < 0)
            or np.any(intervals[:, 0] >= intervals[:, 2])):
        raise ValueError("invalid_size_intervals")
    missing = str(answer["missing_toward"]).upper()
    if (missing not in {"LOW", "HIGH", "BOTH", "NONE", "UNKNOWN"} or
            type(answer["partial"]) is not bool or not 0 <= float(answer["size_confidence"]) <= 1):
        raise ValueError("invalid_truncation")
    lo, hi = np.asarray(m["robust_bounds_along_tangent_front_up"])
    e, n = map(np.asarray, (m["supported_tangent_FL"], m["front_normal_toward_camera_FL"]))
    size = np.maximum(intervals[:, 1], hi-lo)
    if np.any(hi-lo > intervals[:, 2]):
        return dict(status="inconsistent_size", intervals=intervals, measured_span=hi-lo)
    extra = size-(hi-lo)
    # Non-cropped or indeterminate ends are expanded symmetrically. The front
    # is a camera-facing support plane, not a claim about semantic orientation.
    l, _, r, _ = m["box_xyxy"]
    du = m["tangent_px_per_m"]
    if (l < 1) != (r >= 639) and abs(du) >= 1:
        missing = "LOW" if (l < 1) == (du > 0) else "HIGH"
    shift = {"LOW": -.5, "HIGH": .5}.get(missing, 0.)
    along = .5*(hi[0]+lo[0]) + shift*extra[0]
    center = along*e+(hi[1]-size[1]/2)*n
    # Anchor visible top when the bottom is cropped. Otherwise preserve the
    # measured vertical midpoint (including wall-mounted or elevated objects).
    edge = m["edge_contact_pixels"]
    fraction = 1. if edge["bottom"] and not edge["top"] else 0. if edge["top"] and not edge["bottom"] else .5
    bottom = max(0., float(lo[2]-fraction*extra[2]))
    return dict(status="ok", center=center, tangent=e, front=n, size=size, intervals=intervals,
                front_yaw_deg=math.degrees(math.atan2(n[1], n[0])), bottom_z_m=bottom,
                top_z_m=bottom+size[2], center_z_m=bottom+size[2]/2, height_reference="object_bottom",
                axis_reliable=m["axis_reliable"], depth_support=m["depth_support"],
                semantic_front_known=False, initial_edge=missing.lower(),
                model=dict(answer, front_sign="TOWARD_CAMERA", front_confidence=0.),
                coordinates=m["frame"], role="Camera-facing geometric convention only, no semantic front")


def process(run, out, port, request=None):
    out.mkdir(parents=True, exist_ok=False)
    stage = "input"
    try:
        meta = json.loads((run/"input.json").read_bytes())
        depth_file = run/"views/current.npz"
        mask_file = run/"perception/mask.png"
        with np.load(depth_file, allow_pickle=False) as data:
            depth = data["depth"].squeeze()
        mask = np.asarray(Image.open(mask_file).convert("L")) > 0
        m = measure(meta, depth, mask)
        save(out/"measurement.json", m)
        if m["status"] != "measured":
            result = dict(status=m["status"])
        else:
            paths = [run/"views/history.png", run/"views/current.png"]
            for path in paths:
                with Image.open(path) as image:
                    if image.size != (640, 480) or image.mode != "RGB":
                        raise ValueError("invalid_rgb")
            current = np.array(Image.open(paths[1]))
            outer = np.pad(mask, 1)
            inner = np.logical_and.reduce([outer[j:j+480, i:i+640] for j, i in ((0,1),(2,1),(1,0),(1,2))])
            current[mask & ~inner] = [255, 0, 255]
            paths.append(out/"annotation.png")
            Image.fromarray(current).save(paths[-1])
            stage = "prior"
            if request is None:
                from ch4_trip_prior import ask as request
            reply = request(port, paths, prompt(m))
            save(out/"prior.json", reply)
            choice = reply["raw"]["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError("incomplete_response")
            result = fuse(m, json.loads(choice["message"]["content"]))
        result.update(uid=meta["uid"], fork=meta["fork"], target=meta["target"],
                      mask_sha256=hashlib.sha256(mask_file.read_bytes()).hexdigest(),
                      depth_file_sha256=hashlib.sha256(depth_file.read_bytes()).hexdigest(),
                      commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                            capture_output=True, text=True).stdout.strip())
    except Exception as exc:
        result = dict(status=stage+"_failed", error=f"{type(exc).__name__}: {exc}"[:500])
        if not (out/"measurement.json").exists():
            save(out/"measurement.json", result)
    save(out/"geometry.json", result)
    return result["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=17669)
    args = parser.parse_args()
    status = process(args.run, args.out, args.port)
    print(status)
    raise SystemExit(0 if status == "ok" else 1)
