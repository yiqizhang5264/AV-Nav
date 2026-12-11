"""Audit the 16 full posterior fields at measured rays; optionally extract official meshes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def hit_depth(vertices,faces,camera,directions,scale):
    scene=o3d.t.geometry.RaycastingScene(nthreads=2)
    vertices=o3d.core.Tensor(vertices.astype("float32"))
    faces=o3d.core.Tensor(faces.astype("uint32"))
    scene.add_triangles(vertices,faces)
    rays=np.concatenate([np.broadcast_to(camera,directions.shape),directions],axis=1)
    return scene.cast_rays(o3d.core.Tensor(rays.astype("float32")),nthreads=2)["t_hit"].numpy()/scale


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--official",action="store_true")
    args=p.parse_args()
    parent=args.run
    dest=parent/("official_meshes" if args.official else "audit_measured_rays")
    dest.mkdir(parents=False,exist_ok=False)
    t=json.loads((parent/"transform.json").read_bytes())
    scale=t["scale_per_m"]
    cam=(np.array(t["original_camera_world_m"])-t["center_world_m"])*scale
    data=np.load(parent/"input.npz")
    measured=data["points"]-cam
    ref=np.linalg.norm(measured,axis=1)/scale
    directions=measured/(ref*scale)[:,None]
    records=[]
    if args.official:
        # gpytoolbox.marching_cubes is an array-casting wrapper around this
        # exact extension entry point. Importing just the binding avoids the
        # unrelated optimization package imported by gpytoolbox.__init__.
        from gpytoolbox_bindings import _marching_cubes_cpp_impl
        fields=np.load(parent/"zero_fields.npy", mmap_mode="r")
        ax=np.linspace(-1.75,1.75,100)
        coords=np.stack(np.meshgrid(ax,ax,ax,indexing="ij"),-1).reshape(-1,3)
    for i in range(16):
        fname=f"mesh_{i:02d}.npz"
        with np.load(parent/fname) as f:
            depths=hit_depth(f["verts"],f["faces"],cam,directions,scale)
        row=dict(mesh=i, measured_rays=len(ref))
        if args.official:
            verts,faces=_marching_cubes_cpp_impl(np.array(fields[i]).ravel().astype("float64"),coords,100,100,100,0.)
            official=hit_depth(verts,faces,cam,directions,scale)
            common=np.isfinite(official)&np.isfinite(depths)
            diff=np.abs(official[common]-depths[common])
            row.update(official_vs_lorensen_hit_mismatch=int((np.isfinite(official)!=np.isfinite(depths)).sum()),
                       official_difference_p95_m=float(np.quantile(diff,.95)),
                       official_difference_max_m=float(diff.max()),v=len(verts),f=len(faces))
            np.savez_compressed(dest/fname,verts=verts.astype("float32"),faces=faces.astype("int32"))
            row["sha256"]=hashlib.sha256((dest/fname).read_bytes()).hexdigest()
            depths=official
        valid=np.isfinite(depths)
        deviation=depths[valid]-ref[valid]
        row.update(hit=int(valid.sum()),early_over_10cm=int((deviation < -.1).sum()),
                   late_over_10cm=int((deviation>.1).sum()),
                   abs_error_median_m=float(np.median(np.abs(deviation))),
                   abs_error_p90_m=float(np.quantile(np.abs(deviation),.9)))
        records.append(row)
    output=dict(rays="actual scan mask/depth/pose; sensor range to first posterior surface in metres",
                n_per_mesh=len(ref),rows=records)
    (dest/"audit.json").write_text(json.dumps(output,indent=2))
    print([(k, min(r[k] for r in records),max(r[k] for r in records))
           for k in ("hit","early_over_10cm","abs_error_median_m")])


if __name__=="__main__":
    main()
