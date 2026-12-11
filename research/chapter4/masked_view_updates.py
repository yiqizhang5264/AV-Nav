"""Paired, post-motion semantic masking on complete source_views datasets (CPU).

The two readouts share a real endpoint, motion, available depth and the complete
source evidence. Only the second receives the endpoint detector and mask. This
tests detector-stage evidence changes, not VQA, a recovered episode, or STOP.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image


RULES = dict(sensor_hfov_deg=79, turn_deg=30, native_yolo_gate=.80,
             depth_min_m=.50,depth_max_m=5.,visible_depth_tolerance_m=.10,
             min_visible_support_pixels=20,min_visible_source_fraction=.20,
             min_association_support_fraction=.50,gt_same_instance_mask_iou=.50)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(x):
    return sha256(x).hexdigest()


def dump(path, obj):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(obj,stream,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False)
        stream.write("\n")


def semantic_truth(det):
    """Privileged adjudication only. A shared category is insufficient to bind identity."""
    if not det or not det.get("gt"):
        return "unknown",None
    ious=det["gt"]
    matches=[int(g["instance"]) for g in ious if g["mask_iou"] >= RULES["gt_same_instance_mask_iou"]]
    if len(matches)==1:
        return "true",matches[0]
    if all(g["mask_iou"]==0 for g in ious):
        return "no_legal_overlap",None
    return "ambiguous_partial_overlap",None


def source_support(depth,mask):
    valid=mask & np.isfinite(depth) & (depth>=RULES["depth_min_m"]) & (depth<=RULES["depth_max_m"])
    h,w=depth.shape
    f=(w/2)/np.tan(np.deg2rad(RULES["sensor_hfov_deg"]/2))
    y,x=np.where(valid)
    z=depth[valid]
    return np.stack([(x-w/2)*z/f,(y-h/2)*z/f,z],axis=1)


def bind(points,end_depth,end_mask,motions):
    """Project source mask into the achieved camera, z-buffer and check measured depth.

    Collectors disable sliding. Each translation length is measured; rotated
    endpoints use the declared actuator quantization. Incomplete trajectories
    retain their row but cannot receive a semantic update.
    """
    h,w=end_depth.shape
    f=(w/2)/np.tan(np.deg2rad(RULES["sensor_hfov_deg"]/2))
    yaw=dx=dz=0.
    for move in motions:
        action=move["action"]
        if action==1:
            dx+=move["moved_m"]*np.sin(yaw)
            dz+=move["moved_m"]*np.cos(yaw)
        elif action in (2,3):
            yaw+=np.deg2rad(-RULES["turn_deg"] if action==2 else RULES["turn_deg"])
        else:
            raise ValueError("unsupported action")
    x,y,z=(points-[dx,0,dz]).T
    axial=x*np.sin(yaw)+z*np.cos(yaw)
    k=np.flatnonzero((axial>=RULES["depth_min_m"])&(axial<=RULES["depth_max_m"]))
    u=np.rint(w/2+f*(x[k]*np.cos(yaw)-z[k]*np.sin(yaw))/axial[k]).astype(int)
    v=np.rint(h/2+f*y[k]/axial[k]).astype(int)
    visible=(u>=0)&(v>=0)&(u<w)&(v<h)
    idx=v[visible]*w+u[visible]
    buffer=np.full(h*w,np.inf,dtype=np.float32)
    np.minimum.at(buffer,idx,axial[k[visible]])
    selected=np.flatnonzero(np.isfinite(buffer))
    dep=end_depth.ravel()[selected]
    ok=np.isfinite(dep)&(dep>=RULES["depth_min_m"])&(dep<=RULES["depth_max_m"])
    consistent=selected[ok&(np.abs(dep-buffer[selected])<=RULES["visible_depth_tolerance_m"])]
    overlap=int(np.count_nonzero(end_mask.ravel()[consistent]))
    frac=len(consistent)/max(1,len(points))
    qualified=len(consistent)>=RULES["min_visible_support_pixels"] and frac>=RULES["min_visible_source_fraction"]
    associated=qualified and overlap/max(1,len(consistent))>=RULES["min_association_support_fraction"]
    return dict(n_source=len(points),n_consistent=len(consistent),n_overlap=overlap,
                n_in_frame=len(selected),n_with_measured_depth=int(np.count_nonzero(ok)),
                n_behind_measured=int(np.count_nonzero(ok&(dep+RULES["visible_depth_tolerance_m"]<buffer[selected]))),
                n_in_measured_free=int(np.count_nonzero(ok&(dep-RULES["visible_depth_tolerance_m"]>buffer[selected]))),
                source_support_fraction=frac,qualified=bool(qualified),associated=bool(associated))


def readout(src_score,end_score,geometry,achieved,same_rgbd,n_detections):
    """Masking suppresses endpoint detector output only; pre-step evidence is retained."""
    gate=RULES["native_yolo_gate"]
    masked="eligible" if src_score>=gate else "pending"
    exposed=masked
    if not achieved:
        typ="incomplete_motion"
    elif same_rgbd:
        typ="same_observation"
    elif geometry["associated"] and end_score is not None:
        if end_score > src_score:
            typ="associated_score_rise"
        elif end_score < src_score:
            typ="associated_score_fall"
        else:
            typ="associated_score_equal"
        if end_score>=gate:
            exposed="eligible"
    elif geometry["qualified"] and n_detections==0:
        # Geometry says source support should have been visible, and an actual
        # detector response was empty. Defer a decision; do not label false.
        typ="qualified_miss"
        exposed="pending"
    elif n_detections==0:
        typ="unqualified_miss"
    elif geometry["qualified"]:
        typ="unbound_detection"
    else:
        typ="insufficient_geometry"
    return typ,masked,exposed


def pair_record(source,endpoint,points,source_meta,endpoint_meta,det_src):
    depth,mask=endpoint
    same=(source_meta["rgb_sha256"]==endpoint_meta["rgb_sha256"] and
          source_meta["depth_sha256"]==endpoint_meta["depth_sha256"])
    geometry=bind(points,depth,mask,endpoint_meta["motions"])
    detections=endpoint_meta["detections"]
    end=detections[0] if detections else None
    score=end["confidence"] if end else None
    typ,before,after=readout(det_src["confidence"],score,geometry,endpoint_meta["achieved"],same,len(detections))
    src_truth,src_id=semantic_truth(det_src if np.any(source[1]) else None)
    end_truth,end_id=semantic_truth(end if np.any(mask) else None)
    if src_id is not None and end_id is not None:
        binding="same_legal_id" if src_id==end_id else "different_legal_id"
    elif end_truth=="no_legal_overlap" and src_id is not None:
        binding="endpoint_no_legal_overlap"
    elif end_id is not None and src_truth=="no_legal_overlap":
        binding="source_no_legal_overlap"
    else:
        binding="unknown"
    return dict(geometry=geometry,signal=typ,masked=before,exposed=after,
                detector_source=det_src["confidence"],detector_endpoint=score,
                source_truth=src_truth,source_instance=src_id,endpoint_truth=end_truth,endpoint_instance=end_id,
                identity_adjudication=binding,endpoint_achieved=endpoint_meta["achieved"],
                endpoint_rgb_sha256=endpoint_meta["rgb_sha256"],endpoint_depth_sha256=endpoint_meta["depth_sha256"],
                endpoint_body_world=endpoint_meta["body_world"],endpoint_detection_count=len(detections))


def geometry_audit(row,trial,source,endpoint):
    """Use pose truth solely to audit the action-derived projection after decisions."""
    rx,ry,rz,rw=trial["start_rotation"]
    require(abs(rx)+abs(rz)<1.e-5, "nonlevel source rotation requires a different camera model")
    yaw=2*np.arctan2(ry,rw) - np.deg2rad(row["prefix"][-1]["right_turns"]*RULES["turn_deg"])
    start=np.asarray(source["body_world"])
    pred=start.copy()
    for motion in endpoint["motions"]:
        if motion["action"]==1:
            pred-=motion["moved_m"]*np.array([np.sin(yaw),0.,np.cos(yaw)])
        else:
            yaw+=np.deg2rad(RULES["turn_deg"] if motion["action"]==2 else -RULES["turn_deg"])
    return float(np.linalg.norm(pred-np.asarray(endpoint["body_world"])))


def load_snapshot(directory,name,meta):
    with np.load(directory/(name+".npz"),allow_pickle=False) as d:
        depth,mask=d["depth"],d["predicted_mask"]
    with Image.open(directory/(name+".png")) as img:
        require(digest(img.convert("RGB").tobytes())==meta["rgb_sha256"],"endpoint RGB hash mismatch")
    require(depth.ndim==2 and depth.shape==mask.shape and mask.dtype==np.bool_, "invalid saved snapshot")
    require(digest(depth.tobytes())==meta["depth_sha256"],"endpoint depth hash mismatch")
    require(mask.any() or not meta["detections"] or all(g["mask_iou"]==0 for g in meta["detections"][0]["gt"]),
            "empty saved top mask disagrees with its recorded Oracle metrics")
    return depth,mask


def summarize(pairs,episodes):
    stats=defaultdict(Counter)
    group_stats=defaultdict(Counter)
    true_changes=defaultdict(set)
    for r in pairs:
        name=r["arm"]
        group_stats[name][r["signal"]]+=1
        stats["signal"][r["signal"]]+=1
        transition=r["masked"]+"->"+r["exposed"]
        stats["transitions"][transition]+=1
        if r["signal"].startswith("associated_"):
            stats["associated_identity"][r["identity_adjudication"]]+=1
        if r["masked"]!=r["exposed"]:
            key=r["source_truth"]+":"+transition
            stats["changes_by_source_truth"][key]+=1
            stats["changes_by_binding"][r["identity_adjudication"]+":"+transition]+=1
            true_changes[key].add(r["row_sha256"])
        if r["signal"]=="qualified_miss":
            stats["qualified_miss_source_truth"][r["source_truth"]]+=1
        for arm in ["masked","exposed"]:
            stats[arm+"_stage_admission"][r["source_truth"]+":"+r[arm]]+=1
    return dict(episodes=dict(episodes),n_pairs=len(pairs),counts={k:dict(v) for k,v in stats.items()},
                per_branch={k:dict(v) for k,v in group_stats.items()},
                changed_unique_prefixes={k:len(v) for k,v in true_changes.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    root=args.source
    meta=json.loads((root/"protocol.json").read_bytes())
    completion=json.loads((root/"complete.json").read_bytes())
    expected={row["row_sha256"]:row for row in meta["samples"]}
    records=[json.loads(x) for x in (root/"outcomes.jsonl").read_bytes().splitlines() if x]
    require(len(expected)==len(records)==completion["n"] and
            {r["row_sha256"] for r in records}==set(expected),"incomplete source census")
    args.out.mkdir(parents=True,exist_ok=False)
    counts=Counter(); pairs=[]
    for r in records:
        key=r["row_sha256"]
        require(r["scene"]==expected[key]["scene"] and r["row_index"]==expected[key]["row_index"],"mismatched identity")
        if not r["acquired"]:
            counts["no_initial_candidate"]+=1
            continue
        counts["triggered"]+=1
        directory=root/(r["scene"]+"_"+str(r["row_index"]))
        sm=r["branches"]["stay"]
        snapshot=load_snapshot(directory,"stay",sm)
        frozen=json.loads((directory/"before_branches.json").read_bytes())
        require(frozen["uid"]==key and frozen["source_rgb_sha256"]==sm["rgb_sha256"] and
                frozen["source_mask_sha256"]==digest(snapshot[1].tobytes()),"source binding failed")
        branch_names=set(meta["plans"])
        if meta.get("extended",False):
            branch_names.update(f"{direction}{n}_aim" for direction in
                                ("ahead","retreat","side_left","side_right") for n in (2,4))
        require(set(r["branches"])==branch_names==set(frozen["frozen_ranks"]["scores"]),"branch census mismatch")
        points=source_support(*snapshot)
        for name,endpoint in r["branches"].items():
            if name in meta["plans"]:
                require(endpoint["commands"]==meta["plans"][name],"fixed plan mismatch")
            require([m["action"] for m in endpoint["motions"]]==endpoint["commands"],"actuation mismatch")
            details=pair_record(snapshot,load_snapshot(directory,name,endpoint),points,sm,endpoint,sm["detections"][0])
            details["body_position_audit_residual_m"]=geometry_audit(r,expected[key],sm,endpoint)
            pairs.append(dict(scene=r["scene"],row_index=r["row_index"],row_sha256=key,category=r["category"],
                              fold=expected[key]["fold"],arm=name,**details))
    tables=summarize(pairs,counts)
    tables["rules"]=RULES
    tables["input_hashes"]={name:digest((root/name).read_bytes()) for name in
                           ["outcomes.jsonl","protocol.json","complete.json"]}
    tables["folds"]=sorted({x["fold"] for x in expected.values()})
    with (args.out/"pairs.jsonl").open("x",encoding="utf8") as f:
        for r in pairs: f.write(json.dumps(r,allow_nan=False)+"\n")
    dump(args.out/"summary.json",tables)
    print(json.dumps(tables,sort_keys=True))


if __name__=="__main__":
    main()
