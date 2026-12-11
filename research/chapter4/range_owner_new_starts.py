"""Forecast on public 180 starts and evaluate only recorded geometry after endpoint unblinding."""
import argparse
from collections import Counter,defaultdict
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter,maximum_filter

from range_owner_predict import ARMS,COLLECTOR,RULES,importance,rankings
from range_owner_evaluate import weight_metrics,selected,action_stats,scene_interval
from range_source_identity import verified,DEV_MANIFEST
from range_surface_owners import HELPERS
from ray_relay import source_plans
from voxel_context_source import digest,put


def wait_for(paths,allowed):
    while not all(p.exists() for p in paths):
        if not allowed:raise ValueError("Inputs are not sealed")
        time.sleep(15)


def main(args):
    manifest=args.base/"registration/manifest.json"
    verified(manifest,DEV_MANIFEST)
    reg={r["row_sha256"]:r for r in json.loads(manifest.read_text())["rows"]}
    if args.mode=="lock":
        verified(args.collector,COLLECTOR)
        loader=importlib.util.spec_from_file_location("frozen_camera_collector",args.collector)
        collector=importlib.util.module_from_spec(loader);loader.loader.exec_module(collector);collector.np=np
        source=args.base/"source"
        wait_for([source/"ready.json"],args.wait)
        authority=json.loads((source/"ready.json").read_text())
        verified(source/"sources.jsonl",authority["sources_sha256"])
        args.out.mkdir(parents=True,exist_ok=False)
        put(args.out/"protocol.json",RULES)
        rows=[]
        for r in map(json.loads,(source/"sources.jsonl").open()):
            uid=r["row_sha256"]
            row=dict(uid=uid,scene=reg[uid]["scene"],category=r["category"])
            rows.append(row)
            if not r["acquired"]:
                row["status"]="no_source"
                continue
            if r["target_boxes"][0]["confidence"]>=.8:
                row["status"]="strong"
                continue
            folder=source/uid
            pp=folder/r["source_arrays"]
            verified(pp,r["npz_sha256"])
            with np.load(pp) as z:
                norm=z["depth_norm"];mask=z["predicted_mask"]
            rgb=np.asarray(Image.open(folder/r["source_image"]).convert("RGB"))
            if digest(rgb.tobytes())!=r["rgb_sha256"]:raise ValueError("Public RGB hash mismatch")
            inter,coords,weights=importance(rgb,norm,mask)
            row.update(status="weak",n_inner=int(inter.sum()),n_saturated=len(coords))
            if len(coords):
                p=args.out/(uid+".npz")
                np.savez_compressed(p,yx=coords,weights=weights.astype(np.float32))
                row["ray_sha"]=digest(p.read_bytes())
            metric=np.where((norm>0)&(norm<1),.5+4.5*norm,np.nan)
            row["choices"]=rankings(norm,mask,inter,coords,weights,
                {"relay":source_plans(mask),"camera14":collector.view_plans(metric,mask,True)})
        if len(rows)!=180 or {r["uid"] for r in rows}!=set(reg):raise ValueError("Source registration mismatch")
        put(args.out/"rows.json",rows)
        put(args.out/"seal.json",dict(n=180,predictions=digest((args.out/"rows.json").read_bytes()),
             protocol=digest((args.out/"protocol.json").read_bytes()),public=authority["sources_sha256"],
             commands_submitted=0))
        return

    end=args.base/"endpoints"
    wait_for([args.pred/"seal.json",end/"complete.json"],args.wait)
    seal=json.loads((args.pred/"seal.json").read_text())
    verified(args.pred/"rows.json",seal["predictions"])
    done=json.loads((end/"complete.json").read_text())
    verified(end/"outcomes.jsonl",done["sha"])
    for f,sha in HELPERS.items():verified(args.helpers/f,sha)
    sys.path.insert(0,str(args.helpers))
    import cloud_point_mesh as native
    cases={r["row_sha256"]:r for r in map(json.loads,(end/"outcomes.jsonl").open())}
    if set(reg)!=set(cases):raise ValueError("Executed rows differ from registered cohort")
    donors=defaultdict(list)
    data={uid:(case,reg[uid],end) for uid,case in cases.items()}
    old=args.base.parent/"ch4_source_views_20261211_g60"
    verified(old/"outcomes.jsonl","cc90bc1e2492abf17d05d0f3dc9b44bb1036752c5a9bcd841386bc3608813246")
    old_meta={r["row_sha256"]:r for r in json.loads((old/"protocol.json").read_text())["samples"]}
    for r in map(json.loads,(old/"outcomes.jsonl").open()):
        uid=r["row_sha256"]
        if uid in data:raise ValueError("Development start reused")
        data[uid]=(r,old_meta[uid],old)
    for uid,(r,ep,root) in data.items():
        for name,b in r["branches"].items():
            area=sum(b["legal_pixels"].values())
            if area and b["achieved"]:donors[r["scene"]].append((area,uid,name))
    selected_sources=defaultdict(list);rows=[]
    for q in json.loads((args.pred/"rows.json").read_text()):
        uid=q["uid"];r=cases[uid]
        o=dict(uid=uid,status=q["status"],scene=q["scene"],category=q["category"]);rows.append(o)
        if q["status"]!="weak":continue
        d=r["branches"]["stay"]["detections"][0]
        overlap=max((x["mask_iou"] for x in d["gt"]),default=0.)
        obj=next((x["instance"] for x in d["gt"] if x["mask_iou"]>=.5),None)
        group="legal" if obj is not None else ("partial" if overlap>0 else "zero")
        o.update(n_saturated=q["n_saturated"],group=group,source_id=obj,
                 pools={p:selected(r,choices,obj) for p,choices in q["choices"].items()})
        if q["n_saturated"]:selected_sources[q["scene"]].append((q,o))
    for scene,rr in selected_sources.items():
        mesh=native.SemanticScene((args.scene_root/reg[rr[0][0]["uid"]]["scene_path"]).parent,scene)
        controls={}
        def render(uid,arm):
            case,meta,root=data[uid]
            return native.frame(case,arm,root,mesh,{meta["row_index"]:meta})
        for q,o in rr:
            uid=q["uid"];case=cases[uid]
            options=[v for v in donors[scene] if v[1]!=uid]
            if not options:
                o["reason"]="no_independent_control"
                continue
            _,duid,arm=max(options)
            if (duid,arm) not in controls:
                *_,controls[duid,arm]=render(duid,arm)
            ref,depth,ids,check=render(uid,"stay")
            o.update(control=controls[duid,arm],source_check=check)
            if not check["passed"] or not controls[duid,arm]["passed"]:
                o["reason"]="source_or_control_failed"
                continue
            p=args.pred/(uid+".npz");verified(p,q["ray_sha"])
            with np.load(p) as z:
                coords=z["yx"];weights=z["weights"]
            y,x=coords.T
            known=(minimum_filter(ids,3)[y,x]==maximum_filter(ids,3)[y,x])&np.isin(ids[y,x],list(mesh.names))
            valid=known&np.isfinite(ref[y,x])&np.isfinite(depth[y,x])&(np.abs(ref[y,x]-depth[y,x])<=.05)
            same=(ids[y,x]==o["source_id"]) if o["source_id"] is not None else np.isin(ids[y,x],[int(i) for i in case["branches"]["stay"]["legal_pixels"]])
            o.update(known_rays=int(valid.sum()),positive_rays=int((valid&same).sum()),
                     metrics={m:weight_metrics(weights[i],same,valid) for i,m in enumerate(ARMS)})
        del mesh
        gc.collect()
    weak=[r for r in rows if r["status"]=="weak"]
    results=dict(n=len(rows),status=Counter(r["status"] for r in rows),exposed=sum(bool(r["n_saturated"]) for r in weak))
    for g in ("legal","partial","zero"):
        subset=[r for r in weak if r["group"]==g and "metrics" in r]
        results[g]=dict(calibrated=len(subset),contrasts={
            left+"_minus_"+right:{f:scene_interval(subset,f,left,right) for f in ("known_precision","known_mass","positive_mass","top_quartile_precision","auc")}
            for left,right in (("center_rgb_range","flat"),("center_rgb_range","center"),("center_rgb_range","center_rgb"),("center","flat"))})
    for pool in ("relay","camera14"):
        results[pool]={left+"_minus_"+right:action_stats([r["pools"][pool] for r in weak],left,right)
            for left,right in (("center_rgb_range","flat"),("center_rgb_range","center"),("center","flat"))}
    args.out.mkdir(exist_ok=False,parents=True)
    put(args.out/"rows.json",rows)
    put(args.out/"summary.json",dict(results=results,predictions=seal["predictions"],observations=done["sha"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("lock","evaluate"),required=True)
    for n in ("base","pred","collector","out","helpers","scene-root"):p.add_argument("--"+n,type=Path,required=n in ("base","out"))
    p.add_argument("--wait",action="store_true")
    main(p.parse_args())
