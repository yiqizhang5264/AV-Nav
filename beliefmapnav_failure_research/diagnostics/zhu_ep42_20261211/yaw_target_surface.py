"""Held-out camera evidence for t262: label 561 is used exclusively for evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rotation(record):
    w, x, y, z = record["camera_wxyz"]
    return Rotation.from_quat([x, y, z, w])


def get_cloud(path, record, semantic_id, focal):
    with np.load(path) as archive:
        depth = archive["depth"]
        labels = archive["labels"]
    assert depth.shape == labels.shape
    assert digest(depth.tobytes()) == record["depth_sha256"]
    h, w = labels.shape
    sel = labels == semantic_id
    assert int(sel.sum()) == record["pix_by_legal_id"].get(str(semantic_id), 0)
    row, col = np.where(sel & np.isfinite(depth) & (depth > 0))
    z = depth[row, col].astype(np.float64)
    camera_points = np.column_stack(((col + 0.5 - w/2)*z/focal, (h/2-row-0.5)*z/focal, -z))
    world = camera_points @ rotation(record).as_matrix().T + np.array(record["camera_position"])
    return world, int(sel.sum()), labels


def voxels(points, edge):
    bins = np.floor(points/edge).astype(np.int64)
    return {tuple(k) for k in bins}


def project_to_reference(points, ref, focal, shape):
    h, w = shape
    xyz = (points - np.array(ref["camera_position"])) @ rotation(ref).as_matrix()
    z = -xyz[:, 2]
    # Coordinates measured from top-left sensor edge (first pixel centre is 0.5,0.5).
    u = xyz[:, 0]*focal/np.where(z > 0, z, 1) + w/2
    v = h/2 - xyz[:, 1]*focal/np.where(z > 0, z, 1)
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, z, inside


def analyze(view_dir, out):
    views_file = view_dir / "views.json"
    records = json.loads(views_file.read_bytes())
    ref = next(r for r in records if r["name"] == "history_262")
    rows = [r for r in records if r["step"] == 262]
    assert len(rows) == 16
    sofa_id = 561
    hfov = 79.
    focal = 640./(2*np.tan(np.deg2rad(hfov)/2))
    ref_pts, _, ref_labels = get_cloud(view_dir / "history_262.npz", ref, sofa_id, focal)
    assert ref_labels.shape == (480, 640)
    tree = cKDTree(ref_pts)
    edges = (0.01, 0.02, 0.05)
    base = {s:voxels(ref_pts, s) for s in edges}
    result = []
    for rec in rows:
        path = view_dir / (rec["name"]+".npz")
        pts, pixels, labels = get_cloud(path, rec, sofa_id, focal)
        u, v, z, inside = project_to_reference(pts, ref, focal, labels.shape)
        nearest = tree.query(pts)[0] if len(pts) else np.empty(0)
        valid_label_overlap = (ref_labels[np.floor(v[inside]).astype(int),
                                          np.floor(u[inside]).astype(int)] == sofa_id)
        per_edge = {}
        for s in edges:
            cells = voxels(pts, s)
            offscreen_cells = voxels(pts[~inside], s)
            per_edge[str(s)] = dict(visible=len(cells), reference_visible=len(base[s]),
                                    new_cell_count=len(cells-base[s]),
                                    new_cells_with_outside_reference_ray=len(offscreen_cells-base[s]))
        row = dict(name=rec["name"], camera_translation_m=float(np.linalg.norm(
            np.asarray(rec["camera_position"])-np.asarray(ref["camera_position"]))),
            official_depth_buffer_sha256=rec["depth_sha256"], input_sha256=digest(path.read_bytes()),
            target_pixels=pixels, finite_pixels=len(pts), target_pixels_outside_reference_frustum=int((~inside).sum()),
            frustum_outside_fraction_of_visible=float((~inside).mean()) if len(pts) else None,
            left_of_reference_frame=int(((u<0)&(z>0)).sum()), right_of_reference_frame=int(((u>=640)&(z>0)).sum()),
            behind_ref_camera=int((z<=0).sum()), in_ref_frustum=int(inside.sum()),
            in_ref_frustum_and_project_to_sofa=int(valid_label_overlap.sum()),
            target_pixels_beyond_ref_distance={str(d):int((nearest>d).sum()) for d in edges},
            voxels=per_edge)
        result.append(row)
    ref_row = next(r for r in result if r["name"]=="history_262")
    assert ref_row["target_pixels_outside_reference_frustum"] == 0 and ref_row["in_ref_frustum_and_project_to_sofa"] == len(ref_pts)
    assert all(ref_row["voxels"][str(d)]["new_cell_count"] == 0 for d in edges)
    payload = dict(uid="p53SfW6mjZe:42", step=262, instance=sofa_id, hfov_deg=hfov,
        width=640,height=480, ref_catalog_sha256=digest(views_file.read_bytes()),
        note="Reference means the t262 frame, not every preceding frame. Voxel grid is aligned to Habitat world origin. Offscreen counts refer to held-out sofa surface samples. Left/right indicators only count forward half-space. Numbers depend on rendered pixel sampling; voxel counts do not measure exact surface area.",
        records=result)
    with out.open("x",encoding="utf-8") as f:
        json.dump(payload,f,indent=2,allow_nan=False)
    for r in result[:5]:
        print(r["name"], r["target_pixels"],r["target_pixels_outside_reference_frustum"],r["voxels"]["0.02"])


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("views",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    analyze(args.views,args.out)
