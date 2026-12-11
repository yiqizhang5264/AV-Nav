"""For all strong zero-legal-overlap Qwen YES endpoints, audit the actual SAM interior offline."""
import argparse
from collections import Counter,defaultdict
import gc
import gzip
import json
from pathlib import Path

import numpy as np
from cloud_point_mesh import PANELS, frame, rows, write, SemanticScene


def audit(root,scene_root,mesh_root,out):
    out.mkdir(parents=True,exist_ok=False)
    signed=[]
    for fold,d in PANELS.items():
        base=root/d
        samples={x["row_sha256"]:x for x in json.loads((base/"protocol.json").read_text())["samples"]}
        cases={x["row_sha256"]:x for x in rows(base/"outcomes.jsonl")}
        verified=mesh_root/("new407_b" if fold=="new407" else fold)
        calibrations=rows(verified/"calibrations.jsonl")
        by_key={(x["row_sha256"],x["arm"]):x for x in calibrations if x["role"]=="endpoint"}
        references={(x["fold"],x["row_sha256"],x["arm"]):x for x in calibrations if x["role"]=="reference"}
        stars=defaultdict(list)
        for v in rows(verified/"points.jsonl"):
            if v["branch"]=="native" and v["review"]=="yes" and v["original_endpoint"]=="zero_overlap":
                stars[(v["row_sha256"],v["arm"])].append(v)
        for scene in sorted({x[0]["scene"] for x in stars.values()}):
            mesh=None
            episodes=None
            for (uid,arm),trials in stars.items():
                c=cases[uid];s=samples[uid]
                if c["scene"]!=scene:
                    continue
                point_votes=[t.get("surface_name") for t in trials if t.get("reason")=="passed" and t.get("independent_calibrated")]
                item=dict(fold=fold,uid=uid,scene=scene,index=c["row_index"],category=c["category"],arm=arm,
                          native_point_names=point_votes,all_points=len(trials),status="missing_independent_calibration")
                record=by_key.get((uid,arm))
                ref=references.get(tuple(record["reference"])) if record and record.get("reference") else None
                if not ref or not ref["passed"]:
                    signed.append(item)
                    continue
                if mesh is None:
                    mesh=SemanticScene((scene_root/s["scene_path"]).parent,scene)
                    with gzip.open(s["source"],"rt") as f:episodes=json.load(f)["episodes"]
                actual,cast,ids,p=frame(c,arm,base,mesh,episodes)
                if not p["passed"]:
                    item["status"]="frame_disagrees"
                    signed.append(item)
                    continue
                with np.load(base/(scene+"_"+str(c["row_index"]))/(arm+".npz")) as z:
                    mask=z["predicted_mask"].astype(bool)
                usable=mask & np.isfinite(actual) & np.isfinite(cast) & (np.abs(actual-cast)<=.05) & (ids>=0)
                hist=Counter(int(i) for i in ids[usable].tolist())
                names=Counter()
                for i,n in hist.items():
                    names[mesh.names.get(i,"unmapped")]+=n
                dominant=names.most_common(1)
                total=int(mask.sum())
                # Absolute majority uses the complete SAM mask, so uncertain pixels
                # cannot promote a weak semantic label to a certified majority.
                majority=dominant[0][0] if dominant and 2*dominant[0][1]>total else None
                item.update(status="calibrated",mask_pixels=total,usable_pixels=int(usable.sum()),
                       names=dict(names.most_common()),dominant_absolute_majority=majority,
                       native_point_matches_majority=bool(majority and point_votes and set(point_votes)=={majority}))
                signed.append(item)
            del mesh,episodes
            gc.collect()
    totals=Counter(x["status"] for x in signed)
    majority_counts=Counter((x["category"],x.get("dominant_absolute_majority")) for x in signed)
    write(out/"audit.json",dict(cameras=len(signed),episodes=len({(x["fold"],x["uid"]) for x in signed}),
         status=dict(totals),target_and_majority=[[a,b,n] for (a,b),n in majority_counts.items()],
         matched=sum(x.get("native_point_matches_majority",False) for x in signed),cameras_detail=signed))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("root","scene_root","mesh_root","out"):
        p.add_argument(field,type=Path)
    args=p.parse_args();audit(args.root,args.scene_root,args.mesh_root,args.out)
