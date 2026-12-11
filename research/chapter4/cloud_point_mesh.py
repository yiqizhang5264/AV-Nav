"""Attribute native nearest goal points using frozen geometry, independent posed controls and RGB-D."""

import argparse
from collections import Counter, defaultdict
import gc
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from cloud_point_identity import norm, positions, probe
from full_panel_mesh import RULES as POSE_RULES
from lockbox_top_reviews import aliases_for
from masked_view_updates import semantic_truth
from semantic_mesh_audit import SemanticScene


PANELS = {"fit288":"ch4_source_views_20261211_f288", "dev60":"ch4_source_views_20261211_g60",
          "new407":"ch4_source_views_20261211_h407"}
RULES = {"metric_axial_tolerance_m":.05, "point_neighborhood":"single semantic ID in 3x3 around nearest pixel",
         "source_identity":"unique source top-mask IoU >=0.50", "reference":"highest positive pixel count at distinct row in the same HM3D scene across archived panels; actual reached poses only",
         "reference_scope":"calibration uses native instance IDs, metric depth and legal instance pixel counts; excluded from online selection",
         "pixel":"nearest integer on supplied native array coordinates", "full_frame":POSE_RULES}


def rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def frame(case, arm, data, mesh, episodes):
    end = case["branches"][arm]
    yaw = -30*case["prefix"][-1]["right_turns"] + 30*sum((a==2)-(a==3) for a in end["commands"])
    episode = episodes[case["row_index"]]
    ray_depth, ids = mesh.render(end["body_world"], episode["start_rotation"], yaw)
    array_path = data / f"{case['scene']}_{case['row_index']}" / (arm+".npz")
    with np.load(array_path) as f:
        ref = f["depth"]
    good = np.isfinite(ref) & (ref>0)
    usable = good & np.isfinite(ray_depth)
    error = abs(ray_depth[usable]-ref[usable])
    coverage = float(usable.sum()/max(1,good.sum()))
    med = float(np.median(error)) if len(error) else None
    frac = float(np.mean(error<.05)) if len(error) else None
    expected = {int(k):int(v) for k,v in end["legal_pixels"].items()}
    delta = sum(abs(int((ids==k).sum())-n) for k,n in expected.items())
    tolerance = max(POSE_RULES["semantic_absolute_pixel_tolerance"],
                    POSE_RULES["semantic_relative_pixel_tolerance"]*sum(expected.values()))
    safe = (med is not None and med <= POSE_RULES["median_depth_error_max_m"] and
            frac >= POSE_RULES["depth_fraction_5cm_min"] and coverage >= POSE_RULES["coverage_min"] and delta<=tolerance)
    info = dict(row_sha256=case["row_sha256"],row_index=case["row_index"],arm=arm,achieved=end["achieved"],
                scene=case["scene"],scene_pixels_legal=sum(expected.values()),coverage=coverage,
                median_error_m=med,within_05m=frac,count_error=delta,count_tolerance=tolerance,passed=safe)
    return ref,ray_depth,ids,info


def write(path, data):
    with path.open("x",encoding="utf8") as output:
        json.dump(data,output,indent=2,allow_nan=False,ensure_ascii=False)


def run(root, scene_root, fold, endpoints, out):
    byrow = {}
    donors = defaultdict(list)
    aliases = None
    for tag, dirname in PANELS.items():
        data = root/dirname
        protocol = json.loads((data/"protocol.json").read_bytes())
        samples = {a["row_sha256"]:a for a in protocol["samples"]}
        if tag==fold:
            aliases = aliases_for(protocol, [root/PANELS["fit288"]/"protocol.json"])
        for case in rows(data/"outcomes.jsonl"):
            key = case["row_sha256"]
            item = (case,samples[key],data)
            if tag==fold:
                byrow[key] = item
            if not case["acquired"]:
                continue
            for arm,end in case["branches"].items():
                area = sum(end["legal_pixels"].values())
                if area and end["achieved"]:
                    donors[case["scene"]].append((area,tag,key,arm,item))
    source = rows(endpoints)
    if len({(r["row_sha256"],r["arm"]) for r in source}) != len(source):
        raise ValueError("duplicate endpoint")
    byscene = defaultdict(list)
    for entry in source:
        case,sm,data = byrow[entry["row_sha256"]]
        if (case["scene"],case["row_index"],case["category"]) != (entry["scene"],entry["row_index"],entry["category"]):
            raise ValueError("mismatched source record")
        byscene[case["scene"]].append(entry)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"protocol.json",dict(rules=RULES,endpoint_sha256=hashlib.sha256(endpoints.read_bytes()).hexdigest(),
                                   fold=fold,n=len(source),source=str(endpoints)))
    counts=Counter()
    reasons=Counter()
    total=0
    with (out/"points.jsonl").open("x",encoding="utf8") as file, (out/"calibrations.jsonl").open("x",encoding="utf8") as calib:
        for scene,group in sorted(byscene.items()):
            checks={}
            episodes_by_file={}
            mesh=None
            def ready(sm):
                nonlocal mesh
                if mesh is None:
                    mesh=SemanticScene((scene_root/sm["scene_path"]).parent,scene)
                if sm["source"] not in episodes_by_file:
                    with gzip.open(sm["source"],"rt") as f:
                        episodes_by_file[sm["source"]]=json.load(f)["episodes"]
                return episodes_by_file[sm["source"]]
            for entry in group:
                key,arm=entry["row_sha256"],entry["arm"]
                case,sm,data=byrow[key]
                end=case["branches"][arm]
                options=list(positions(entry))
                observed=end["achieved"] and any(goal is not None for _,_,goal in options)
                source_det=case["branches"]["stay"]["detections"]
                _,source_id=semantic_truth(source_det[0]) if source_det else ("unknown",None)
                reference=None
                if observed:
                    episodes=ready(sm)
                    ref,ray,ids,meta=frame(case,arm,data,mesh,episodes)
                    candidates=(d for d in donors[scene] if d[4][0]["row_index"]!=case["row_index"])
                    best=max(candidates,key=lambda d:d[:4],default=None)
                    if best:
                        _,tag,k,barm,(bc,bsm,bdata)=best
                        if (tag,k,barm) not in checks:
                            *_,x=frame(bc,barm,bdata,mesh,ready(bsm));checks[tag,k,barm]=x
                            calib.write(json.dumps(dict(role="reference",fold=tag,**x))+"\n")
                        reference=checks[tag,k,barm]
                    calib.write(json.dumps(dict(role="endpoint",fold=fold,
                               reference=[best[1],best[2],best[3]] if best else None,**meta))+"\n")
                for seed,branch,goal in options:
                    record=dict(fold=fold,row_sha256=key,row_index=case["row_index"],scene=scene,arm=arm,
                                seed=seed,branch=branch,category=case["category"],original_endpoint=entry.get("original_endpoint"),
                                review=entry.get("review"),source_instance=source_id,achieved=end["achieved"])
                    if not end["achieved"] or goal is None:
                        value=dict(point_identity="unknown",reason="unreached_pose" if not end["achieved"] else "no_point")
                    else:
                        value=probe(goal,ref,ray,ids,legal={int(i) for i in end["legal_pixels"]},source_instance=source_id,
                                  names=mesh.names,aliases={norm(case["category"]),norm(aliases[case["category"]])},
                                  pose_calibrated=meta["passed"],scene_calibrated=reference["passed"] if reference else None)
                        value.update(pose_calibrated=meta["passed"],independent_calibrated=reference["passed"] if reference else None)
                    counts[branch,value["point_identity"]]+=1;reasons[branch,value["reason"]]+=1
                    file.write(json.dumps(dict(**record,**value),allow_nan=False)+"\n");total+=1
            file.flush();calib.flush()
            del mesh;gc.collect()
    write(out/"completed.json",dict(fold=fold,endpoints=len(source),point_records=total,
          by_gate_identity={str(k):v for k,v in counts.items()},by_gate_reason={str(k):v for k,v in reasons.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("scene_root",type=Path);p.add_argument("fold",choices=PANELS)
    p.add_argument("endpoints",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.root,a.scene_root,a.fold,a.endpoints,a.out)
