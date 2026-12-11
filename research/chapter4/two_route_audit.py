"""Frozen CPU audit of strict, deferred-track and unfiltered endpoint referrals.

No future branch or privileged labels enter the decision at a reached endpoint.
This diagnostic never merges an instance using a bearing-cone match alone.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from masked_view_updates import (RULES,bind,digest,dump,geometry_audit,load_snapshot,
                                 readout,require,semantic_truth,source_support)


PROTOCOL=dict(depth_support_min=.2, min_depth_samples=20, candidate_overlap_min=.1,
              source_depth_quantiles=[.10,.90], metric_margin_m=.25, range_grid_size=12,
              target_gate=RULES["native_yolo_gate"], max_referrals_per_endpoint=1)


def projected_boxes(box, shape, source_z, valid_fraction, motions):
    """A bearing-only interval includes the infinite-depth, rotation-only limit.

    This limit does not manufacture measured depths beyond the sensor range.
    With adequate measured support, a local quantile interval replaces the full
    ray. Rectangle compatibility records a plausible origin, not a match.
    """
    h,w=shape
    f=w/2/np.tan(np.deg2rad(RULES["sensor_hfov_deg"]/2))
    x1,y1,x2,y2=box
    corners=np.array([[x1,y1],[x1,y2],[x2,y1],[x2,y2]])
    rays=np.c_[(corners[:,0]-w/2)/f,(corners[:,1]-h/2)/f,np.ones(4)]
    reliable=len(source_z)>=PROTOCOL["min_depth_samples"] and valid_fraction>=PROTOCOL["depth_support_min"]
    near,far=RULES["depth_min_m"],RULES["depth_max_m"]
    if reliable:
        lo,hi=np.quantile(source_z,PROTOCOL["source_depth_quantiles"])
        near=max(near,lo-PROTOCOL["metric_margin_m"])
        far=min(far,hi+PROTOCOL["metric_margin_m"])
    yaw=dx=dz=0.
    for m in motions:
        if m["action"]==1:
            dx+=m["moved_m"]*np.sin(yaw); dz+=m["moved_m"]*np.cos(yaw)
        else:
            yaw+=np.deg2rad(-RULES["turn_deg"] if m["action"]==2 else RULES["turn_deg"])
    rects=[]
    depths=list(np.geomspace(near,far,PROTOCOL["range_grid_size"]))
    if not reliable:
        depths.append(None)
    for distance in depths:
        xyz=rays if distance is None else rays*distance-[dx,0,dz]
        x,y,z=xyz.T
        z2=x*np.sin(yaw)+z*np.cos(yaw)
        if np.any(z2<=.05):continue
        u=w/2+f*(x*np.cos(yaw)-z*np.sin(yaw))/z2
        v=h/2+f*y/z2
        rects.append((u.min(),v.min(),u.max(),v.max()))
    return rects


def coverage(a,b):
    intersection=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    small=min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
    return intersection/max(1e-6,small)


def choose(rule,src_high,obs,associated,boxes):
    """Each arm can enqueue one box; source and new identities stay distinct."""
    high=[i for i,d in enumerate(obs) if d["confidence"]>=PROTOCOL["target_gate"]]
    if not high:
        return "no_high_return",None
    if associated and 0 in high:
        return ("already_eligible",None) if src_high else ("bound_source",0)
    if rule=="strict":
        return "unresolved",None
    if rule=="any_high":
        return "independent_track",max(high,key=lambda i:obs[i]["confidence"])
    consistent=[i for i in high if any(coverage(obs[i]["xyxy"],b)>=PROTOCOL["candidate_overlap_min"] for b in boxes)]
    if len(consistent)==1:
        return "independent_track",consistent[0]
    return ("multiple_origin_hypotheses",None) if consistent else ("no_origin_support",None)


def distances(z,total):
    if len(z)<20 or len(z)/max(1,total)<PROTOCOL["depth_support_min"]:
        return "low_or_missing_depth"
    m=float(np.median(z))
    return "near_0.5_to_2m" if m<=2 else "middle_2_to_4m" if m<=4 else "far_4_to_5m"


def occlusion(g):
    n=g["n_with_measured_depth"]
    if n<20:return "insufficient_projected_depth"
    if g["n_behind_measured"]/n>=.5:return "at_least_half_occluded"
    if g["n_behind_measured"]:return "partly_occluded"
    return "no_occlusion_measured"


def counts(rows):
    tab=defaultdict(Counter)
    uid=defaultdict(set)
    for r in rows:
        sig=r["signal"]; sc=r["scene"]; key=r["row_sha256"]
        tab["signals"][sig]+=1
        tab["strata_depth"][r["distance_stratum"]]+=1
        tab["strata_occlusion"][r["occlusion_stratum"]]+=1
        tab["signals_by_depth"][r["distance_stratum"]+" / "+sig]+=1
        tab["signals_by_occlusion"][r["occlusion_stratum"]+" / "+sig]+=1
        if r["oracle_same_source_crossing"]:
            tab["oracle_same_source_crossing_by_arm"][r["arm"]]+=1
            uid["oracle_same_source_crossings"].add(key)
        for method,m in r["methods"].items():
            act=m["action"]; truth=m["endpoint_truth"]
            tab[method+"_actions"][act]+=1
            if m["endpoint_index"] is not None:
                tab[method+"_referrals"][truth]+=1
                tab[method+"_identity"][m["binding"]]+=1
                tab[method+"_by_depth"][r["distance_stratum"]+" / "+truth]+=1
                tab[method+"_by_occlusion"][r["occlusion_stratum"]+" / "+truth]+=1
                uid[method+"_"+truth+"_episodes"].add(key)
                uid[method+"_"+truth+"_scenes"].add(sc)
        if r["endpoint_achieved"] and r["body_position_audit_residual_m"]>.03:
            tab["pose_audit"]["error_gt_3cm"]+=1
    return dict(n_pairs=len(rows),n_triggers=len({r["row_sha256"] for r in rows}),
                tables={k:dict(v) for k,v in tab.items()},unique={k:len(v) for k,v in uid.items()})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--previous-samples",type=Path,nargs="*",default=[])
    args=ap.parse_args()
    root=args.source
    meta=json.loads((root/"protocol.json").read_bytes()); end=json.loads((root/"complete.json").read_bytes())
    samples={r["row_sha256"]:r for r in meta["samples"]}
    data=[json.loads(x) for x in (root/"outcomes.jsonl").read_bytes().splitlines()]
    require(len(data)==len(samples)==end["n"] and {r["row_sha256"] for r in data}==set(samples),"incomplete census")
    previous=[row for p in args.previous_samples for row in json.loads(p.read_bytes())["samples"]]
    known_keys={r["row_sha256"] for r in previous};known_scenes={r["scene"] for r in previous}
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    zero=[]
    for r in data:
        k=r["row_sha256"];sc=r["scene"];cohort="known_prefix" if k in known_keys else "known_scene" if sc in known_scenes else "new_scene"
        if not r["acquired"]:
            zero.append(dict(scene=sc,row_sha256=k,cohort=cohort));continue
        directory=root/(sc+"_"+str(r["row_index"]))
        sm=r["branches"]["stay"]; src=sm["detections"][0]
        depth,mask=load_snapshot(directory,"stay",sm)
        fr=json.loads((directory/"before_branches.json").read_bytes())
        require(fr["uid"]==k and fr["source_rgb_sha256"]==sm["rgb_sha256"] and
                fr["source_mask_sha256"]==digest(mask.tobytes()),"source hash mismatch")
        names=set(r["branches"])
        require(len(names)==(14 if meta.get("extended",False) else 6) and names==set(fr["frozen_ranks"]["scores"]),"bad branch census")
        points=source_support(depth,mask);z=points[:,2]
        valid_fraction=len(z)/max(1,int(mask.sum()));distance=distances(z,mask.sum())
        src_truth,src_id=semantic_truth(src if mask.any() else None)
        src_high=src["confidence"]>=PROTOCOL["target_gate"]
        for name,ep in r["branches"].items():
            require([m["action"] for m in ep["motions"]]==ep["commands"],"action mismatch")
            ed,em=load_snapshot(directory,name,ep)
            g=bind(points,ed,em,ep["motions"])
            same=ep["rgb_sha256"]==sm["rgb_sha256"] and ep["depth_sha256"]==sm["depth_sha256"]
            ds=ep["detections"];plain=[{"xyxy":d["xyxy"],"confidence":d["confidence"]} for d in ds]
            rect=projected_boxes(src["xyxy"],depth.shape,z,valid_fraction,ep["motions"])
            typ,_,_=readout(src["confidence"],plain[0]["confidence"] if plain else None,g,ep["achieved"],same,len(ds))
            decided={}
            for method in ("strict","two_route","any_high"):
                if same or not ep["achieved"]:
                    dec,idx="no_new_reached_view",None
                else:
                    dec,idx=choose(method,src_high,plain,g["associated"],rect)
                # Oracle adjudication starts only here. Only the top mask is
                # stored per endpoint, so lower boxes with no positive IoU
                # cannot be distinguished from an empty segmentation.
                gt,oid=semantic_truth(ds[idx]) if idx is not None else ("unknown",None)
                if idx==0 and not em.any() or idx not in (None,0) and gt=="no_legal_overlap":
                    gt,oid="unknown",None
                binding=("same_legal" if src_id==oid else "different_legal") if src_id is not None and oid is not None else "unknown"
                decided[method]=dict(action=dec,endpoint_index=idx,endpoint_truth=gt,binding=binding)
            oracle=bool(ep["achieved"] and not same and not src_high and src_id is not None and
                        any(d["confidence"]>=PROTOCOL["target_gate"] and semantic_truth(d)[1]==src_id for d in ds))
            rows.append(dict(scene=sc,row_sha256=k,row_index=r["row_index"],cohort=cohort,category=r["category"],
                             arm=name,distance_stratum=distance,occlusion_stratum=occlusion(g),source_valid_fraction=valid_fraction,
                             n_valid_source=len(z),source_mask_pixels=int(mask.sum()),source_truth=src_truth,
                             source_instance=src_id,source_confidence=src["confidence"],signal=typ,
                             geometry=g,methods=decided,oracle_same_source_crossing=oracle,
                             endpoint_rgb_sha256=ep["rgb_sha256"],endpoint_depth_sha256=ep["depth_sha256"],
                             endpoint_achieved=ep["achieved"],body_position_audit_residual_m=geometry_audit(r,samples[k],sm,ep)))
    def subset(names):
        rec=[row for row in rows if row["cohort"] in names];rep=counts(rec)
        rep["no_trigger_episodes"]=sum(row["cohort"] in names for row in zero)
        return rep
    summary=dict(rules={**RULES,**PROTOCOL},dataset_hash=digest((root/"outcomes.jsonl").read_bytes()),
                 source_protocol_hash=digest((root/"protocol.json").read_bytes()),folds=meta["folds"],
                 previous_protocol_hashes=[digest(p.read_bytes()) for p in args.previous_samples],
                 all=subset({"known_prefix","known_scene","new_scene"}),new_prefix=subset({"known_scene","new_scene"}),
                 new_scene=subset({"new_scene"}),no_trigger_distribution=dict(Counter(z["cohort"] for z in zero)))
    dump(args.out/"summary.json",summary)
    with (args.out/"pairs.jsonl").open("x",encoding="utf8") as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False)+"\n")
    print("episodes",len(data),"pairs",len(rows),"changed",summary["all"]["unique"])


if __name__=="__main__":
    main()
