"""Offline stochastic-surface geometry control on pre-action robot camera candidates."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

if __package__:
    from .source_pair import digest,save
else:
    from source_pair import digest,save

ORIGINAL_ROOT=Path("/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/experiments/zhu_gp_ep42_20261211")
ORIGINAL_SCRIPT=ORIGINAL_ROOT/"post_code/beliefmapnav_failure_research/diagnostics/zhu_ep42_20261211/posterior.py"
POSTERIOR_SHA="125386b4c6d22ea297d0b50c72bb82c84a33f987c44ae1b6fc3ec04e39e5fd57"
UPSTREAM="31dd1fe04920b6c51f56d0347e93894bf37bc8fc"


def oriented_scan(depth,mask):
    h,w=depth.shape
    yy,xx=np.indices((h,w))
    focal=.5*w/math.tan(math.radians(79)/2)
    pts=np.stack(((xx+.5-w/2)*depth/focal,(h/2-yy-.5)*depth/focal,-depth),axis=2)
    good=binary_erosion(mask & np.isfinite(depth) & (depth>.5) & (depth<5.),
                        structure=np.ones((3,3),dtype=bool))
    dx=np.roll(pts,-1,axis=1)-np.roll(pts,1,axis=1)
    dy=np.roll(pts,-1,axis=0)-np.roll(pts,1,axis=0)
    normals=np.cross(dx,dy)
    mag=np.linalg.norm(normals,axis=2)
    good &= (np.abs(dx[:,:,2])<.06)&(np.abs(dy[:,:,2])<.06)&(mag>1e-8)
    good &= (xx%4==2)&(yy%4==2)
    points=pts[good]
    normals=normals[good]/mag[good,None]
    normals[(normals*points).sum(axis=1)>0]*=-1
    return points,normals


def inputs(source,geometry):
    meta=json.loads((source/"protocol.json").read_text())
    ps=json.loads(geometry.read_text())
    if meta["manifest_sha256"]!=ps["manifest_sha256"]:raise ValueError("Mismatched prospective geometry")
    values={r["uid"]:r for r in ps["rows"]}
    for row in meta["samples"]:
        pred=values[row["row_sha256"]]
        if not pred["triggered"]:continue
        snap=source/f'{row["scene"]}_{row["row_index"]}'/"stay.npz"
        with np.load(snap) as data:
            depth,mask=data["depth"],data["predicted_mask"].astype(bool)
        if hashlib.sha256(depth.tobytes()).hexdigest()!=pred["source_depth_sha256"]:raise ValueError("Source depth changed")
        cloud,normals=oriented_scan(depth,mask)
        yield row,pred,snap,cloud,normals


def register(fit,dev,out):
    reg=[]
    for name,path in (("fit",fit),("dev_case",dev)):
        for r,p,snap,pts,ns in inputs(path,path/"surface_predictions_ad5379c.json"):
            if name=="dev_case" and (r["scene"],r["row_index"])!=("qk9eeNeR4vw",16432):continue
            reg.append(dict(cohort=name,scene=r["scene"],row_index=r["row_index"],uid=r["row_sha256"],
               category=r["category"],source=str(snap),source_sha=digest(snap),cloud_n=len(pts),
               source_rgb=p["source_rgb"],commands=p["commands"]))
    chosen=[]
    for category in sorted({r["category"] for r in reg if r["cohort"]=="fit"}):
        eligible=[r for r in reg if r["cohort"]=="fit" and r["category"]==category and r["cloud_n"]>=16]
        if eligible:chosen.append(min(eligible,key=lambda r:hashlib.sha256(("ch4-gp-20261212/"+r["uid"]).encode()).hexdigest()))
    chosen.extend(r for r in reg if r["cohort"]=="dev_case" and r["cloud_n"]>=16)
    save(out,dict(protocol="One fit row per category by seeded row-hash rank, minimum 16 valid normals; named dev case separately. Source only. No endpoint label for training case selection. 16 posterior draws; original GP hyperparameters. Fixed 14 robot poses; camera-local Y-up. Optical depth 0.5–5m, 64x48 virtual raster.",entries=reg,chosen=[r["uid"] for r in chosen]))


def rays(commands,center,scale):
    theta=0.
    eye=np.zeros(3)
    for action in commands:
        if action==1:eye+=.25*np.array([math.sin(theta),0.,-math.cos(theta)])
        elif action in (2,3):theta+=math.radians(-30 if action==2 else 30)
        else:raise ValueError("Unsupported source action")
    forward=np.array([math.sin(theta),0.,-math.cos(theta)])
    right=np.array([math.cos(theta),0.,math.sin(theta)])
    v,u=np.indices((48,64))
    focal=32/math.tan(math.radians(79)/2)
    direction=forward+(u[...,None]+.5-32)/focal*right+(24-v[...,None]-.5)/focal*np.array([0,1,0])
    origins=np.broadcast_to((eye-center)*scale,direction.shape)
    return np.ascontiguousarray(np.concatenate((origins,direction),axis=-1),dtype=np.float32)


def geometry(case,spec,center,scale):
    import open3d as o3d
    with np.load(case/"input.npz") as s:tree=cKDTree(s["points"])
    bundles={k:rays(seq,center,scale) for k,seq in spec["commands"].items()}
    values={k:[] for k in bundles}
    start=time.monotonic()
    for i in range(16):
        with np.load(case/f"mesh_{i:02d}.npz") as mesh:
            model=o3d.t.geometry.RaycastingScene(nthreads=3)
            model.add_triangles(o3d.core.Tensor(mesh["verts"].astype(np.float32)),o3d.core.Tensor(mesh["faces"].astype(np.uint32)))
        for j,(k,group) in enumerate(bundles.items()):
            t=model.cast_rays(o3d.core.Tensor(group),nthreads=3)["t_hit"].numpy()
            hit=np.isfinite(t)&(t>=.5*scale)&(t<=5*scale)
            xyz=group[hit,:3]+group[hit,3:]*t[hit,None]
            if len(xyz):
                # Noise matches the published geometry objective. Never use
                # achieved images or target masks to score a candidate camera.
                xyz=xyz+.01*np.random.default_rng([0,i,j]).standard_normal(xyz.shape)
                value=float(np.mean(tree.query(xyz)[0]**2))
            else:value=None
            values[k].append(value)
    scores={k:float(np.mean(v)) for k,v in values.items() if all(x is not None for x in v)}
    chosen=min(scores,key=lambda k:(-scores[k],len(spec["commands"][k]),k)) if scores else None
    return dict(utility="one-sided mean squared distance to the source scan; original stochastic geometry with a physically restricted camera pool",
                all_16_draws_required=True,scores=scores,chosen=chosen,samples=values,
                render_seconds=time.monotonic()-start)


def run(plan,out):
    info=json.loads(plan.read_text())
    upstream=ORIGINAL_ROOT/"upstream_ssh"
    if digest(ORIGINAL_SCRIPT)!=POSTERIOR_SHA or subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()!=UPSTREAM:
        raise ValueError("Original GP implementation changed")
    script=ORIGINAL_SCRIPT.read_text()
    changes={"torch.cuda.set_per_process_memory_fraction(0.40,dev)":"assert dev.type == 'cpu'",
             "torch.cuda.get_device_name(dev)":"'CPU'","torch.cuda.max_memory_allocated(dev)":"None"}
    for old,new in changes.items():
        if script.count(old)!=1:raise ValueError("Unexpected backend source")
        script=script.replace(old,new)
    out.mkdir(exist_ok=True,parents=True)
    runner=out/"posterior_cpu_worker.py"
    if not runner.exists():runner.write_text(script)
    elif runner.read_text()!=script:raise ValueError("Changed posterior worker")
    cpu_python="/home/zyq/miniconda3/envs/strive/bin/python"
    # This subprocess only solves the offline GP on CPUs. Habitat, RGB-D and
    # deployed model inference come from the existing VLFM environment.
    env=dict(os.environ,PYTHONPATH=str(upstream),CUDA_VISIBLE_DEVICES="",PYTHONNOUSERSITE="1",TORCHDYNAMO_DISABLE="1",
             OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",PYTHONDONTWRITEBYTECODE="1")
    errors=0
    for uid in info["chosen"]:
        spec=next(r for r in info["entries"] if r["uid"]==uid)
        case=out/uid
        if (case/"geometry.json").exists():continue
        case.mkdir(exist_ok=True)
        src=Path(spec["source"])
        if digest(src)!=spec["source_sha"]:raise ValueError("Source file changed")
        with np.load(src) as a:pts,norm=oriented_scan(a["depth"],a["predicted_mask"].astype(bool))
        center=(pts.max(axis=0)+pts.min(axis=0))/2
        scale=2.5/np.ptp(pts,axis=0).max()
        pick=np.linspace(0,len(pts)-1,min(2048,len(pts)),dtype=int)
        if not (case/"input.npz").exists():
            np.savez_compressed(case/"input.npz",points=((pts[pick]-center)*scale).astype("f4"),normals=norm[pick].astype("f4"))
            save(case/"transform.json",dict(center_camera=center.tolist(),scale_per_m=float(scale),original_normals=len(pts),used=len(pick)))
        if not (case/"posterior_metadata.json").exists():
            with (case/f"solver_{time.time_ns()}.log").open("xb") as log:
                cmd=[cpu_python,"-u",str(runner),str(case),"--device","cpu"]
                ret=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            if ret.returncode:
                print("FAILED",uid,ret.returncode,flush=True)
                errors+=1
                if errors>=2:raise RuntimeError("Two unsuccessful posterior solves; inspect logs before further work")
                continue
        result=geometry(case,spec,center,scale)
        save(case/"geometry.json",result)
        print("DONE",spec["cohort"],spec["category"],spec["scene"],spec["row_index"],result["chosen"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="mode",required=True)
    a=s.add_parser("register")
    for name in ("fit","dev","output"):a.add_argument(name,type=Path)
    b=s.add_parser("run")
    for name in ("plan","output"):b.add_argument(name,type=Path)
    args=p.parse_args()
    if args.mode=="register":register(args.fit,args.dev,args.output)
    else:run(args.plan,args.output)
