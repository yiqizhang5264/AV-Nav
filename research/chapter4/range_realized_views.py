"""Check physical visibility of original saturated surfaces after nominal straight controls."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial.transform import Rotation

from range_source_identity import ARCHIVE, verified
from ray_relay import FOCAL
from voxel_context_source import put


def end_projection(xs, ys, depth, src_rot, src, end_rot, end):
    # Habitat depth is optical -Z; projected images use half-pixel centres.
    xyz=np.column_stack([(xs-319.5)*depth/FOCAL,-(ys-239.5)*depth/FOCAL,-depth])
    target=end_rot.inv().apply(src_rot.apply(xyz)+(np.asarray(src)-end))
    z=-target[:,2]
    ok=z>.5
    x=np.full(len(z),-10000,dtype=int)
    y=x.copy()
    x[ok]=np.rint(319.5+target[ok,0]*FOCAL/z[ok]).astype(int)
    y[ok]=np.rint(239.5-target[ok,1]*FOCAL/z[ok]).astype(int)
    return x,y,z,ok&(x>=0)&(x<640)&(y>=0)&(y<480)


def inspect(ep,trial,folder,obj,angles):
    stay=trial["branches"]["stay"]
    with np.load(folder/"stay.npz") as z:
        raw=z["depth"]
        interior=minimum_filter(z["predicted_mask"].astype(np.uint8),size=11,mode="constant",cval=1)>0
    yy,xx=np.nonzero(interior & np.isfinite(raw) & (raw>5))
    if not len(xx):
        return None
    ix=np.linspace(0,len(xx)-1,min(len(xx),1024),dtype=int)
    xx,yy=xx[ix],yy[ix]
    zz=raw[yy,xx]
    rotation=Rotation.from_quat(ep["start_rotation"])*Rotation.from_euler("y",-30*trial["prefix"][-1]["right_turns"],degrees=True)
    origin=np.array(stay["body_world"])
    output={}
    for arm,forwards in angles.items():
        b=trial["branches"][arm]
        cmds=b["commands"]
        if cmds[:forwards]!=[1]*forwards or any(a not in (2,3) for a in cmds[forwards:]):
            raise ValueError("Published camera does not begin with specified forward primitive count")
        yaw=30*(cmds.count(2)-cmds.count(3))
        destination=np.asarray(b["body_world"])
        direction=rotation.apply([0,0,-1])
        translation=destination-origin
        ahead=float(direction@translation)
        cross=float(np.linalg.norm(translation-ahead*direction))
        x,y,z,visible=end_projection(xx,yy,zz,rotation,origin,
                  rotation*Rotation.from_euler("y",yaw,degrees=True),destination)
        possible=visible&(z<=4.75)
        with np.load(folder/(arm+".npz")) as measured:
            end_depth=measured["depth"]
            mask=measured["predicted_mask"]
        valid_indices=np.flatnonzero(possible)
        actual=end_depth[y[possible],x[possible]]
        direct=(actual>.5)&(actual<=4.75)&np.isfinite(actual)
        agrees=direct & (np.abs(actual-z[possible])<=.1)
        supported=agrees & mask[y[possible],x[possible]]
        det=b["detections"][0] if b["detections"] else None
        same=bool(det and obj is not None and any(o["instance"]==obj and o["mask_iou"]>=.5 for o in det["gt"]))
        if arm=="stay" and (possible.any() or cross>.0001):
            raise ValueError("Saturated identity view was counted as measurable")
        output[arm]=dict(achieved=b["achieved"],commands=cmds,source_rays=len(xx),actual_yaw_delta=yaw,
              horizontal_forward_m=ahead,orthogonal_motion_m=cross,geometrically_possible=int(len(valid_indices)),
              depth_agrees_10cm=int(agrees.sum()),depth_and_detection_mask=int(supported.sum()),
              physical_within_2cm=int((direct & (np.abs(actual-z[possible])<=.02)).sum()),
              actual_same_iou=same,agrees_if_same=int(supported.sum()) if same else 0)
    return output


def main(args):
    p_sha,o_sha,size=ARCHIVE[args.cohort]
    verified(args.root/"protocol.json",p_sha)
    verified(args.root/"outcomes.jsonl",o_sha)
    meta={r["row_sha256"]:r for r in json.loads((args.root/"protocol.json").read_text())["samples"]}
    counts=Counter()
    rows=[]
    angles={"stay":0,"left":0,"right":0} if args.pure_turns else {"stay":0,"forward":1,"ahead2_aim":2,"ahead4_aim":4}
    for trial in map(json.loads,(args.root/"outcomes.jsonl").open()):
        if not trial["acquired"]:
            counts["no_source"]+=1
            continue
        det=trial["branches"]["stay"]["detections"][0]
        if det["confidence"]>=.8:
            counts["strong"]+=1
            continue
        counts["weak"]+=1
        legal=next((o["instance"] for o in det["gt"] if o["mask_iou"]>=.5),None)
        group="legal" if legal is not None else ("partial" if any(o["mask_iou"]>0 for o in det["gt"]) else "zero")
        ep=meta[trial["row_sha256"]]
        folder=args.root/f"{ep['scene']}_{ep['row_index']}"
        observed=inspect(ep,trial,folder,legal,angles)
        if observed:
            rows.append(dict(uid=ep["row_sha256"],scene=ep["scene"],row_index=ep["row_index"],group=group,views=observed))
    summary={}
    for group in ("all","legal","partial","zero"):
        group_rows=[r for r in rows if group=="all" or r["group"]==group]
        summary[group]={}
        for name in angles:
            m=[r["views"][name] for r in group_rows]
            reached=[a for a in m if a["achieved"]]
            s=dict(n=len(m),reached=len(reached),target_matching=sum(a["actual_same_iou"] for a in reached),
                   any_depth_agreement=sum(a["depth_agrees_10cm"]>0 for a in reached),
                   same_support_views=sum(a["agrees_if_same"]>0 for a in reached))
            for key in ("geometrically_possible","depth_agrees_10cm","physical_within_2cm","depth_and_detection_mask","agrees_if_same"):
                s[key]=float(np.mean([a[key]/a["source_rays"] for a in reached])) if reached else None
            summary[group][name]=s
    args.out.mkdir(parents=True,exist_ok=False)
    put(args.out/"rows.json",rows)
    pairs={}
    if args.pure_turns:
        for group_name in ("all","legal","partial","zero"):
            selected=[r for r in rows if group_name=="all" or r["group"]==group_name]
            values=[(r["views"]["left"],r["views"]["right"]) for r in selected]
            summaries={}
            for key in ("depth_agrees_10cm","physical_within_2cm","depth_and_detection_mask","agrees_if_same"):
                summaries[key]=dict(either=sum(a[key]>0 or b[key]>0 for a,b in values),
                    both=sum(a[key]>0 and b[key]>0 for a,b in values),
                    only_left=sum(a[key]>0 and b[key]==0 for a,b in values),
                    only_right=sum(a[key]==0 and b[key]>0 for a,b in values))
            magnitudes=[np.hypot(q["horizontal_forward_m"],q["orthogonal_motion_m"]) for vs in values for q in vs]
            pairs[group_name]=dict(n=len(selected),outcomes=summaries,max_translation_m=max(magnitudes,default=0.))
    put(args.out/"summary.json",dict(cohort=args.cohort,registered=size,status=counts,groups=summary,turn_pairs=pairs,
        protocol=p_sha,raw=o_sha,tolerance_m=.1))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cohort",choices=ARCHIVE,required=True)
    p.add_argument("--pure-turns",action="store_true")
    for name in ("root","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
