"""Measure how spatial quantization changes a real mask's image support, independently of feature fusion."""
import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from review_reuse_cameras import rotation
from source_pair import ROOT,POLICY,digest,save
from summarize_review_transfer import GROUPS


def leakage(points,rc,eye,start,rs,mask,width,phase):
    local=(points-start)@rs
    centres=(np.floor(local/width-phase+.5)+phase)*width
    coords=(centres@rs.T+start-eye)@rc
    z=-coords[:,2]
    f=320/np.tan(np.deg2rad(79/2))
    u=np.trunc(320+f*coords[:,0]/np.maximum(z,1e-8)).astype(int)
    v=np.trunc(240-f*coords[:,1]/np.maximum(z,1e-8)).astype(int)
    inside=(z>0)&(z<5.)&(u>=0)&(u<640)&(v>=0)&(v<480)
    hit=inside & mask[v.clip(0,479),u.clip(0,639)]
    return float(np.mean(~hit)),float(np.mean(~inside))


def run(base,out):
    out.mkdir(parents=True,exist_ok=False)
    source=base/"review_transfer_census01/rows.json"
    config=POLICY/"config/openspace/build.py"
    # Read the pinned literal configuration without importing any simulator or initializing a GPU.
    import runpy
    params=runpy.run_path(str(config))["get_config"]("hm3d")
    native=params["voxel_size"]
    if native!=.25 or params["block_resolution"]!=1:raise ValueError("Changed deployed HM3D geometry")
    phases=np.array(list(itertools.product((0.,.5),repeat=3)))
    widths=(native/5,native/2,native)
    save(out/"design.json",dict(source=digest(source),config=digest(config),code=digest(Path(__file__)),
         native_voxel_size_m=native,block_resolution=params["block_resolution"],widths_m=widths,
         design="All 342 bound source/write pairs; both real RGB-D masks. Evenly spaced sample of at most 2048 measured mask pixels within 0.5--5m, no filled depth. In initial robot-aligned axes, quantize each physical point to its nearest cell centre, then reproject into the same real image using its measured camera pose. Quantify fraction of mask rays whose cell-centre pixel lies outside that same mask, including outside FOV. Compare 0.05, 0.125 and source-config 0.25m under 8 predeclared half-cell translations; centre phase and the range across translation means are retained. Aggregate per frame, not by treating pixels as independent episodes. Control with original unquantized rays must be identical (round to nearest original pixel). This is a quantization sensitivity test. It does not load Open3D's running map, actual native colour patches, CLIP features, or room labels, and cannot assign a navigation failure to voxel fusion."))
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as fp:
        meta={x["episode_uid"]:x for x in csv.DictReader(fp)}
    labels={r["uid"]:r for r in json.loads(source.read_text())}
    records=[];stats=defaultdict(list);f=320/np.tan(np.deg2rad(79/2))
    for cohort,(reg,cam,_,_) in GROUPS.items():
        for i,c in enumerate(json.loads((base/reg/"physical_registration.json").read_text())["rows"]):
            uid=c["uid"];lab=labels[uid]
            if lab["status"]!="bound_pair":continue
            folder=base/cam/uid.replace(":","_")
            x=json.loads((base/cam/f"{i:03d}_{uid.replace(':','_')}.json").read_text())
            start=np.asarray(json.loads(meta[uid]["start_position_json"]))
            quat=json.loads(meta[uid]["start_rotation_json"]);rs=rotation([quat[3],*quat[:3]])
            for k,col in (("original_review","before"),("unreviewed_write","after")):
                branch=x["branches"][k];rc=rotation(branch["rotation"]);eye=np.asarray(branch["position"])
                with np.load(folder/(k+".npz"),allow_pickle=False) as z:
                    mask=z["predicted_mask"].astype(bool);d=z["depth"]
                y,u=np.where(mask & np.isfinite(d) & (d>.5) & (d<5.))
                v=dict(uid=uid,cohort=cohort,frame=k,role=lab[col]["role"],scene=lab["scene"],
                       raw_pixels=len(u),mask_pixels=int(mask.sum()),out={})
                records.append(v)
                if not len(u):continue
                ix=np.linspace(0,len(u)-1,min(2048,len(u)),dtype=int)
                u,y=u[ix],y[ix];z=d[y,u]
                local=np.stack(((u-320)*z/f,(240-y)*z/f,-z),axis=1)
                world=local@rc.T+eye
                orig=(world-eye)@rc
                if (not np.array_equal(np.rint(320-f*orig[:,0]/orig[:,2]),u) or
                    not np.array_equal(np.rint(240+f*orig[:,1]/orig[:,2]),y)):
                    raise ValueError("Camera axes or round trip inconsistent")
                for width in widths:
                    data=np.array([leakage(world,rc,eye,start,rs,mask,width,p) for p in phases])
                    v["out"][str(width)]=dict(phase_rates=data[:,0].tolist(),outside_fov=data[:,1].tolist())
                    for role in ("all",v["role"]):
                        stats[(k,role,width)].append(data[:,0])
    summary={}
    for (frame,r,width),rates in stats.items():
        x=np.asarray(rates);phase=x.mean(axis=0);within=x.mean(axis=1)
        summary[f"{frame}/{r}/{width}"]=dict(frames=len(x),equal_frame_phase_mean=float(phase.mean()),
             mean_by_phase=phase.tolist(),median_per_frame=float(np.median(within)),
             frames_above_10pct=int(np.sum(within>.1)),frames_above_50pct=int(np.sum(within>.5)))
    save(out/"rows.json",records)
    save(out/"summary.json",dict(bound_episodes=len(records)//2,total_frames=len(records),
               no_measured_mask=sum(q["raw_pixels"]==0 for q in records),by_frame_role_width=summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.base,a.out)
