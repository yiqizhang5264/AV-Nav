"""Test STRIVE's published camera-framing criteria on a bounded common approach segment."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import minimum_filter

from range_source_identity import verified,ARCHIVE,DEV_MANIFEST
from range_surface_owners import FOLDS
from range_owner_evaluate import selected,action_stats
from ray_relay import FOCAL,measured_obstacles,clear_motion
from voxel_context_source import digest,put


FOLDER="https://github.com/igzat1no/STRIVE/blob/1872d73b7db297705d251df73bf5f08ffed0d749/objnav_agent_with_process_obs.py#L1231"


def view(points,box,steps,yaw):
    x,y,z=points.T
    z=z-.25*steps
    rx=x*np.cos(yaw)-z*np.sin(yaw)
    rz=x*np.sin(yaw)+z*np.cos(yaw)
    with np.errstate(divide="ignore",invalid="ignore"):
        u=320+FOCAL*rx/rz
        v=240+FOCAL*y/rz
    # Fixed STRIVE code converts to integer before the image-boundary check.
    valid=(rz>0)&np.isfinite(u)&np.isfinite(v)
    u=np.trunc(u[valid]);v=np.trunc(v[valid])
    inside=(u>=0)&(u<640)&(v>=0)&(v<480)
    fraction=float(inside.sum()/len(points))
    if inside.any():
        width=float(np.ptp(u[inside]));height=float(np.ptp(v[inside]))
    else:width=height=0.
    w0=box[2]-box[0];h0=box[3]-box[1]
    if w0<=0 or h0<=0:raise ValueError("Invalid source box")
    area=width*height/(w0*h0);scale=np.sqrt(area)
    meets=bool(fraction>.95 and area>1 and width>.8*scale*w0 and height>.8*scale*h0)
    return dict(frac=fraction,area_ratio=float(area),width_ratio=width/w0,height_ratio=height/h0,meets=meets)


def choose(mask,norm,box):
    inter=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
    use=inter&(norm>0)&(norm<1)
    origins=np.argwhere(use)
    if not len(origins):
        return dict(reason="no_direct_cloud",commands=[],points=0,candidates=[])
    y,x=origins.T
    z=.5+4.5*norm[y,x]
    pts=np.column_stack([(x-320)*z/FOCAL,(y-240)*z/FOCAL,z])
    cx,_,cz=np.median(pts,axis=0)
    obstacles=measured_obstacles(norm)
    options=[]
    for n in (4,3,2,1):
        if .25*n>=cz or not clear_motion(obstacles,[1]*n):
            options.append(dict(n=n,eligible=False))
            continue
        phi=float(np.arctan2(cx,cz-.25*n))
        report=view(pts,box,n,phi)
        k=int(np.rint(np.rad2deg(phi)/30.))
        cmd=[1]*n+([3] if k>0 else [2])*abs(k)
        quant=view(pts,box,n,np.deg2rad(30*k))
        options.append(dict(n=n,eligible=True,continuous=report,actuated=quant,commands=cmd))
    first=next((v for v in options if v["eligible"] and v["continuous"]["meets"]),None)
    actual=next((v for v in options if v["eligible"] and v["actuated"]["meets"]),None)
    return dict(reason="published_gate" if first else "fallback_stay",commands=first["commands"] if first else [],
                quantized_gate_commands=actual["commands"] if actual else [],
                points=len(pts),candidates=options)


def forecast(a):
    if a.new:
        reg=a.new/"registration/manifest.json";verified(reg,DEV_MANIFEST)
        source=a.new/"source"
        if not (source/"ready.json").is_file():raise ValueError("Public observations incomplete")
        sha=json.loads((source/"ready.json").read_text())["sources_sha256"]
        verified(source/"sources.jsonl",sha)
        rows=[]
        for row in map(json.loads,(source/"sources.jsonl").open()):
            uid=row["row_sha256"];o=dict(uid=uid,fold="new180");rows.append(o)
            if not row["acquired"]:o["status"]="no_source";continue
            d=row["target_boxes"][0]
            if d["confidence"]>=.8:o["status"]="strong";continue
            p=source/uid/row["source_arrays"];verified(p,row["npz_sha256"])
            with np.load(p) as z:o.update(status="weak",choice=choose(z["predicted_mask"],z["depth_norm"],d["xyxy"]))
    else:
        sha={}
        rows=[]
        for fold,(suffix,_) in FOLDS.items():
            root=a.runs/("ch4_source_views_20261211_"+suffix)
            verified(root/"protocol.json",ARCHIVE[fold][0]);sha[fold]=ARCHIVE[fold][0]
            for sample in json.loads((root/"protocol.json").read_text())["samples"]:
                uid=sample["row_sha256"];o=dict(uid=uid,fold=fold);rows.append(o)
                folder=root/f"{sample['scene']}_{sample['row_index']}"
                if not (folder/"before_branches.json").is_file():o["status"]="no_source";continue
                before=json.loads((folder/"before_branches.json").read_text());d=before["prefix"][-1]["target_boxes"][0]
                if d["confidence"]>=.8:o["status"]="strong";continue
                with np.load(folder/"stay.npz") as z:
                    mask=z["predicted_mask"];norm=(np.clip(z["depth"],.5,5.)-.5)/4.5
                    if digest(mask.tobytes())!=before["source_mask_sha256"]:raise ValueError("Source mask changed")
                    o.update(status="weak",choice=choose(mask,norm,d["xyxy"]))
    a.out.mkdir(exist_ok=False,parents=True)
    put(a.out/"choices.json",rows)
    put(a.out/"seal.json",dict(n=len(rows),model=FOLDER,source=sha,choices=digest((a.out/"choices.json").read_bytes()),
        protocol="Only first weak SAM, directly measured source points after native erosion, centerline 0.25/0.5/0.75/1.0 m, no route past candidate plane or measured collision, reverse search using continuous facing then translate to nearest discrete yaw. Fallback at current position. No pathfinder, full STRIVE backend or extra movement."))


def evaluate(a):
    if a.new:
        root=a.new/"endpoints"
        while not (root/"complete.json").exists():
            if not a.wait:raise ValueError("No sealed endpoints")
            time.sleep(20)
        verified(root/"outcomes.jsonl",json.loads((root/"complete.json").read_text())["sha"])
        data={r["row_sha256"]:r for r in map(json.loads,(root/"outcomes.jsonl").open())}
    else:
        data={}
        for fold,(suffix,_) in FOLDS.items():
            root=a.runs/("ch4_source_views_20261211_"+suffix);verified(root/"outcomes.jsonl",ARCHIVE[fold][1])
            data.update({r["row_sha256"]:r for r in map(json.loads,(root/"outcomes.jsonl").open())})
    lock=json.loads((a.pred/"seal.json").read_text());verified(a.pred/"choices.json",lock["choices"])
    choices=json.loads((a.pred/"choices.json").read_text())
    if len(choices)!=lock["n"] or {r["uid"] for r in choices}!=set(data):raise ValueError("Wrong cohort")
    rows=[];summary={}
    for r in choices:
        if r["status"]!="weak":continue
        c=r["choice"];ep=data[r["uid"]];origin=ep["branches"]["stay"]["detections"][0]
        legal=next((q["instance"] for q in origin["gt"] if q["mask_iou"]>=.5),None)
        kind="legal" if legal is not None else ("partial" if any(q["mask_iou"]>0 for q in origin["gt"]) else "zero")
        plans={"gate":c["commands"],"actuated_gate":c.get("quantized_gate_commands",[]),"stay":[],"forward":[1]}
        actions=selected(ep,{k:dict(name=k,commands=v) for k,v in plans.items()},legal)
        rows.append(dict(uid=r["uid"],fold=r["fold"],scene=ep["scene"],category=ep["category"],reason=c["reason"],group=kind,arms=actions))
    for fold in sorted({r["fold"] for r in rows}):
        rr=[r for r in rows if r["fold"]==fold]
        detail={}
        for k in ("gate","actuated_gate","stay","forward"):
            cases=[r["arms"][k] for r in rr];hit=[r for r in cases if r["captured"]]
            detail[k]=dict(captured=len(hit),moved=sum(bool(r["commands"]) for r in cases),
                 actions=sum(len(r["commands"]) for r in cases),reached=sum(r["reached"] for r in hit),
                 matched=sum(r["same"] for r in hit),strong_matched=sum(r["strong_same"] for r in hit))
        summary[fold]=dict(registered=sum(r["fold"]==fold for r in choices),weak=len(rr),groups=Counter(r["group"] for r in rr),
             reason=Counter(r["reason"] for r in rr),arms=detail,
             paired={ref:action_stats([r["arms"] for r in rr],"gate",ref) for ref in ("stay","forward")})
    a.out.mkdir(exist_ok=False,parents=True)
    put(a.out/"rows.json",rows);put(a.out/"summary.json",dict(groups=summary,choices=lock["choices"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("predict","evaluate"),required=True)
    for n in ("runs","new","pred","out"):p.add_argument("--"+n,type=Path,required=n=="out")
    p.add_argument("--wait",action="store_true");a=p.parse_args()
    (forecast if a.mode=="predict" else evaluate)(a)
