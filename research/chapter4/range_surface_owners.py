"""Independently identify which physical surfaces produced already-archived saturated weak cues."""
import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import minimum_filter,maximum_filter
from range_source_identity import ARCHIVE, verified
from voxel_context_source import put


HELPERS={"cloud_point_mesh.py":"a3971032c128fc85d8a407161f080403c2bef8e5312ecb6dae70c11fa00a8e15",
         "semantic_mesh_audit.py":"84555a0b07eb89be838c890f28ccdc9c9076a271f70962a3c7c815490740f8ab",
         "full_panel_mesh.py":"285770ec2a3742941b8c10e796a9d1da52eed1bd35bf6cab911eb6d189b931dc"}
FOLDS={"fit288":("f288","fit"),"development60":("g60","g60"),"same_scene_fresh407":("h407","h407")}


def measured(ref,mesh,ids,selection,goals,source_id,names):
    consistent=(np.isfinite(ref)&np.isfinite(mesh)&(np.abs(np.where(np.isfinite(mesh),mesh,-1000)-ref)<=.05))
    # Interior semantic agreement reduces small errors at HM3D texture boundaries.
    stable=(minimum_filter(ids,size=3)==maximum_filter(ids,size=3)) & np.isin(ids,list(names))
    ok=selection&consistent&stable
    histogram=Counter(int(i) for i in ids[ok])
    return dict(total=int(selection.sum()),trusted=int(ok.sum()),valid_depth=int((selection&consistent).sum()),
        legal=sum(v for k,v in histogram.items() if k in goals),
        matched=histogram[source_id] if source_id is not None else None,
        objects=[dict(instance=i,name=names.get(i,"unassigned"),n=n) for i,n in histogram.most_common()])


def main(a):
    for f,sha in HELPERS.items():
        verified(a.helpers/f,sha)
    sys.path.insert(0,str(a.helpers))
    import cloud_point_mesh as c
    byscene=defaultdict(list)
    donors=defaultdict(list)
    records={}
    counts=Counter()
    for fold,(suffix,ring) in FOLDS.items():
        root=a.runs/("ch4_source_views_20261211_"+suffix)
        verified(root/"protocol.json",ARCHIVE[fold][0])
        verified(root/"outcomes.jsonl",ARCHIVE[fold][1])
        samples={r["row_sha256"]:r for r in json.loads((root/"protocol.json").read_text())["samples"]}
        for case in map(json.loads,(root/"outcomes.jsonl").open()):
            key=case["row_sha256"]
            records[key]=(case,samples[key],root)
            if not case["acquired"]:continue
            for arm,b in case["branches"].items():
                area=sum(b["legal_pixels"].values())
                if b["achieved"] and area:
                    donors[case["scene"]].append((area,key,arm))
        path=a.audit/f"rangering_{ring}_0da5e9f"/"rows.json"
        for row in json.loads(path.read_text()):
            counts[fold+"/weak"]+=1
            if row["saturated"]:
                byscene[row["scene"]].append((fold,row))
    a.out.mkdir(exist_ok=False,parents=True)
    put(a.out/"protocol.json",dict(helpers=HELPERS,cohorts={k:v[0] for k,v in ARCHIVE.items()},
        eligible=dict(counts),selected=sum(map(len,byscene.values())),require="independent positive view of a different registered start, full scene/depth and legal pixel checks, per-pixel known homogeneous 3x3 class ID, metric agreement <=5cm"))
    with (a.out/"rows.jsonl").open("x") as results:
        for scene,requests in sorted(byscene.items()):
            first=records[requests[0][1]["uid"]][1]
            mesh=c.SemanticScene((a.scene_root/first["scene_path"]).parent,scene)
            checks={}
            for fold,row in requests:
                uid=row["uid"];case,sample,root=records[uid]
                # frame() needs the issued start quaternion only; use the release row
                # already bound to the source's identity and underlying dataset hash.
                pair=(case,sample,root)
                pos=next((d["instance"] for d in case["branches"]["stay"]["detections"][0]["gt"] if d["mask_iou"]>=.5),None)
                out=dict(uid=uid,cohort=fold,scene=scene,category=row["category"],row_index=sample["row_index"],
                         source_group=row["group"],source_id=pos)
                def render(item,arm):
                    k,s,r=item
                    return c.frame(k,arm,r,mesh,{s["row_index"]:s})
                options=[d for d in donors[scene] if d[1]!=uid]
                if options:
                    _,donor,arm=max(options)
                    if (donor,arm) not in checks:
                        *_,calibration=render(records[donor],arm)
                        checks[donor,arm]=calibration
                    out["independent_control"]=checks[donor,arm]
                ref,depth,ids,cal=render(pair,"stay")
                out["source_calibration"]=cal
                out["accepted"]=bool(options and out["independent_control"]["passed"] and cal["passed"])
                if out["accepted"]:
                    with np.load(root/f"{scene}_{sample['row_index']}"/"stay.npz") as z:
                        mask=z["predicted_mask"]
                    inner=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
                    selection=inner & (ref>=5)
                    if int(selection.sum())!=row["saturated_pixels"]:
                        raise ValueError("Original depth censoring identity mismatch")
                    goals={int(i) for i in case["branches"]["stay"]["legal_pixels"]}
                    out["physical"]=measured(ref,depth,ids,selection,goals,pos,mesh.names)
                results.write(json.dumps(out,sort_keys=True,allow_nan=False)+"\n")
                results.flush()
            del mesh
            gc.collect()
    rows=[json.loads(l) for l in (a.out/"rows.jsonl").open()]
    reports={}
    for fold in FOLDS:
        by_group={}
        for group in ("legal","partial","zero"):
            group_rows=[r for r in rows if r["cohort"]==fold and r["source_group"]==group]
            good=[r for r in group_rows if r["accepted"]]
            hist=Counter()
            for r in good:
                for i in r["physical"]["objects"]:hist[i["name"]]+=i["n"]
            by_group[group]=dict(n=len(group_rows),passed=len(good),
                any_trusted_legal=sum(r["physical"]["legal"]>0 for r in good),
                majority_all_pixel_legal=sum(2*r["physical"]["legal"]>=r["physical"]["total"] for r in good),
                min_trusted_coverage=min((r["physical"]["trusted"]/r["physical"]["total"] for r in good),default=None),
                surface_names=hist)
        reports[fold]=by_group
    put(a.out/"summary.json",dict(groups=reports,selected=len(rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("runs","audit","helpers","scene-root","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    main(p.parse_args())
