"""Construct the scan for the GP from predicted mask and metric optical depth only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dst = args.out / "input.npz"
    if dst.exists():
        raise FileExistsError(dst)
    view = next(x for x in json.loads((args.source / "views/views.json").read_bytes())
                if x["name"] == "history_262")
    mask_path = args.source / "perception/history_262_yolov7_0_mask.png"
    with np.load(args.source / "views/history_262.npz") as f:
        depth = f["depth"].copy()  # archive also contains GT; it is never accessed
    mask = np.array(Image.open(mask_path).convert("L")) > 0
    h, w = mask.shape
    row, col = np.indices((h, w))
    focal = w / (2 * np.tan(np.deg2rad(79) / 2))
    fx = (col + 0.5 - w / 2) / focal
    fy = (h / 2 - row - 0.5) / focal
    point = np.stack([fx * depth, fy * depth, -depth], axis=-1)
    ds = binary_erosion(mask & np.isfinite(depth) & (depth > 0.5) & (depth < 5),
                        structure=np.ones((3, 3), dtype=bool))
    ux = np.roll(point, -1, axis=1) - np.roll(point, 1, axis=1)
    uy = np.roll(point, -1, axis=0) - np.roll(point, 1, axis=0)
    normal = np.cross(ux, uy)
    mag = np.linalg.norm(normal, axis=-1)
    ds &= (np.abs(ux[..., 2]) < 0.06) & (np.abs(uy[..., 2]) < 0.06) & (mag > 1e-8)
    # A fixed four-pixel stride controls angular density without semantic oracles.
    ds &= (col % 4 == 2) & (row % 4 == 2)
    cam_points = point[ds]
    cam_normals = normal[ds] / mag[ds, None]
    cam_normals[(cam_points * cam_normals).sum(axis=1) > 0] *= -1
    qw,qx,qy,qz = view["camera_wxyz"]
    rot = Rotation.from_quat([qx,qy,qz,qw])
    camera = np.asarray(view["camera_position"])
    world_points = rot.apply(cam_points) + camera
    world_normals = rot.apply(cam_normals)
    center = (world_points.max(axis=0) + world_points.min(axis=0)) / 2
    scale = 2.5 / np.ptp(world_points, axis=0).max()
    points = (world_points - center) * scale
    np.savez_compressed(dst, points=points.astype("f4"), normals=world_normals.astype("f4"),
                        world_points=world_points, world_normals=world_normals,
                        row=row[ds], col=col[ds])
    meta = dict(center_world_m=center.tolist(), scale_per_m=float(scale),
                original_camera_world_m=camera.tolist(), original_camera_wxyz=view["camera_wxyz"],
                n=len(points), native_resolution=[w,h], hfov=79, stride=4, extent_world_m=np.ptp(world_points,axis=0).tolist(),
                point_cloud_frame="right-handed Habitat world axes; Y-up, standardized by the observed AABB only",
                normalization="observed midrange, largest visible AABB edge spans 2.5 upstream units",
                clipping="3x3 mask erosion; exclude >6cm depth jumps across centered two-pixel normal stencil",
                depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest(),
                mask_png_sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest(),
                input_file_sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
    (args.out/"transform.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
