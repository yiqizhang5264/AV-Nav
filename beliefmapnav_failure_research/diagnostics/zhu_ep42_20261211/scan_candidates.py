"""One-step prospective scans of inferred surfaces; no simulator labels or future frames."""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def unit(vec):
    return vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-12)


def camera_pool(transform, prospective):
    center = np.asarray(transform["center_world_m"])
    scale = transform["scale_per_m"]
    cameras = []
    for i in range(120):
        angle = 2 * np.pi * i / ((1 + np.sqrt(5)) / 2)
        z = 1 - 2 * (i + 0.5) / 120
        radius_xy = np.sqrt(1 - z * z)
        eye = 2.5 * np.array([radius_xy * np.cos(angle), radius_xy * np.sin(angle), z])
        cameras.append((f"sphere_{i:03d}", eye, unit(-eye), 50, 50, 30.))
    for c in prospective["candidates"]:
        eye = (np.asarray(c["camera_world_xyz_m"]) - center) * scale
        cameras.append((c["name"], eye, np.array(c["optical_forward_world_xyz"]), 64, 48, 79.))
    return cameras


def ray_bundle(camera):
    _, eye, direction, width, height, fov = camera
    right = unit(np.cross(direction, [0., 1., 0.]))
    up = unit(np.cross(right, direction))
    fx = 0.5 * width / np.tan(0.5 * np.deg2rad(fov))
    y, x = np.mgrid[:height, :width]
    delta = (direction + (x[..., None] + 0.5 - width / 2) / fx * right
             - (y[..., None] + 0.5 - height / 2) / fx * up)
    return np.ascontiguousarray(np.concatenate([np.broadcast_to(eye, delta.shape), delta], axis=-1),
                                dtype=np.float32)


def open3d_scans(vertices, faces, rays, threads):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
    scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(faces.astype('uint32')))
    mesh_normals = np.zeros_like(vertices)
    tri = vertices[faces]
    areas = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for corner in range(3):
        np.add.at(mesh_normals, faces[:, corner], areas)
    mesh_normals = unit(mesh_normals)
    for batch in rays:
        hit = scene.cast_rays(o3d.core.Tensor(batch), nthreads=threads)
        t = hit['t_hit'].numpy()
        valid = np.isfinite(t)
        origins, directions = batch[valid, :3], batch[valid, 3:]
        xyz = origins + t[valid, None] * directions
        face_ids = hit['primitive_ids'].numpy()[valid]
        uv = hit['primitive_uvs'].numpy()[valid]
        weights = np.column_stack([1 - uv.sum(axis=1), uv])
        n = unit((mesh_normals[faces[face_ids]] * weights[:, :, None]).sum(axis=1))
        n[(n * directions).sum(axis=1) > 0] *= -1
        yield xyz, n


def official_scans(vertices, faces, cameras, source, device):
    import torch
    from pytorch3d.renderer import look_at_view_transform
    src = source / "bayesian_nbv/scan/scan.py"
    spec = importlib.util.spec_from_file_location("zhu_unchanged_scanner", src)
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    verts = torch.as_tensor(vertices, device=device)
    tris = torch.as_tensor(faces, dtype=torch.int64, device=device)
    for start in range(0, len(cameras), 5):
        chunk = cameras[start:start+5]
        _, _, _, width, height, fov = chunk[0]
        assert all((c[3],c[4],c[5]) == (width,height,fov) for c in chunk)
        fx = 0.5 * width / np.tan(np.deg2rad(fov * 0.5))
        K = torch.tensor([[fx,0,width/2],[0,fx,height/2],[0,0,1]], device=device).float()
        origins = np.array([c[1] for c in chunk])
        endpoints = origins + np.array([c[2] for c in chunk])
        R, T = look_at_view_transform(eye=origins, at=endpoints, device=device)
        P, N, _, mask = impl.simulate_scan_batched(verts, tris, None, R, T, K, height, width,
                                                  device=device, flip_back_normals=True)
        for index in range(len(chunk)):
            yield P[index][mask[index]].cpu().numpy(), N[index][mask[index]].cpu().numpy()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gp", type=Path)
    ap.add_argument("prospective", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--backend", choices=["open3d", "official"], default="open3d")
    ap.add_argument("--upstream", type=Path)
    ap.add_argument("--mesh-dir", type=Path, help="Alternate isosurface extraction of the same GP fields")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    cams = camera_pool(json.loads((args.gp/"transform.json").read_bytes()),
                       json.loads(args.prospective.read_bytes()))
    bundle = [ray_bundle(camera) for camera in cams]
    names = np.asarray([c[0] for c in cams])
    observed = np.load(args.gp/"input.npz")["points"]
    tree = cKDTree(observed)
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    camera_data = [dict(name=k, eye_std=eye.tolist(), direction_world=d.tolist(),
                        width=w, height=h, horizontal_fov_deg=fov) for k, eye, d, w, h, fov in cams]
    (out/"cameras.json").write_text(json.dumps(camera_data,indent=2))
    started = time.monotonic()
    complete = []
    sample_scores = []
    for s in range(16):
        mesh_file = (args.mesh_dir or args.gp) / f"mesh_{s:02d}.npz"
        with np.load(mesh_file) as mesh:
            verts = mesh["verts"].astype(np.float32)
            faces = mesh["faces"].astype(np.int64)
        if args.backend == "open3d":
            batches = open3d_scans(verts, faces, bundle, args.threads)
        else:
            batches = official_scans(verts, faces, cams, args.upstream, args.device)
        points, normals, scores, offsets = [], [], [], [0]
        for i, (p,n) in enumerate(batches):
            points.append(p)
            normals.append(n)
            offsets.append(offsets[-1] + len(p))
            # Official reconstruction implementation uses one-sided MEAN squared NN distance.
            # Follow its configured simulated point noise; keep unperturbed observations on disk.
            rng = np.random.default_rng([0,s,i])
            perturbed = p + 0.01 * rng.standard_normal(p.shape)
            scores.append(float(np.mean(tree.query(perturbed)[0] ** 2)) if len(p) else None)
        outfile = out / f"scan_{s:02d}.npz"
        np.savez_compressed(outfile, names=names, offsets=offsets, points=np.concatenate(points),
                            normals=np.concatenate(normals))
        complete.append(dict(sample=s, mesh_sha=sha(mesh_file), scan_sha=sha(outfile)))
        sample_scores.append(scores)
        print(s, len(verts), offsets[-1], round(time.monotonic() - started, 2), flush=True)
    ranks = {}
    for group, indexes in [('sphere', range(120)), ('ground',range(120,len(cams)))]:
        rows = []
        for i in indexes:
            vals = [r[i] for r in sample_scores]
            avg = float(np.mean(vals)) if None not in vals else None
            rows.append(dict(name=str(names[i]), mean=avg, samples=vals))
        ranks[group] = sorted(rows,key=lambda r:(r['mean'] is None, -(r['mean'] or 0)))
    meta = dict(backend=args.backend, mesh_directory=str(args.mesh_dir or args.gp),
                elapsed=time.monotonic()-started,
                source_input_sha=sha(args.gp/"input.npz"), source_transform_sha=sha(args.gp/"transform.json"),
                prospective_camera_sha=sha(args.prospective), utility="released ChamferRunner single directional mean squared nearest neighbour distance", samples=complete, groups=ranks)
    (out/"geometry_ranks.json").write_text(json.dumps(meta,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
