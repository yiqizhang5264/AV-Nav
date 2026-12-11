"""Audit every prior weak, zero-legal-IoU source accepted by the unmodified verifier."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import gc
import hashlib

import numpy as np
from cloud_point_mesh import PANELS, frame, rows, write, SemanticScene


def run(root,scenes,reviews,out,fresh=None):
    out.mkdir(parents=True,exist_ok=False)
    signed={}
    byscene=defaultdict(list)
    panels={fold:root/folder for fold,folder in PANELS.items()}
    if fresh is not None:
        panels["fresh180"]=fresh
    for fold,data in panels.items():
        protocol=json.loads((data/"protocol.json").read_bytes())
        refs={s["row_sha256"]:s for s in protocol["samples"]}
        for c in rows(data/"outcomes.jsonl"):
            uid=c["row_sha256"]
            signed[(fold,uid)]=(c,refs[uid],data)
            if not c["acquired"]:
                continue
            for a,b in c["branches"].items():
                area=sum(b["legal_pixels"].values())
                if b["achieved"] and area:
                    byscene[c["scene"]].append((area,fold,uid,a))
    n=Counter();todo=defaultdict(list);result=[]
    for p in sorted((reviews/"reviews").glob("*.json")):
        q=json.loads(p.read_bytes())
        if q["arm"]!="stay" or q["status"]!="reviewed" or q["score"]>=.80:
            continue
        fold,uid=(q["fold"] if fresh is None else "fresh180"),q["row_sha256"]
        c,ident,data=signed[(fold,uid)]
        b=c["branches"]["stay"]
        if (b["rgb_sha256"],b["detections"][0]["confidence"])!=(q["rgb_sha256"],q["score"]):
            raise ValueError("Recorded source is not the reviewed weak box")
        n[(fold,"weak_forced_review")]+=1
        if q["parsed"]!="yes":
            continue
        n[(fold,"yes")]+=1
        g=b["detections"][0]["gt"]
        if max(e["mask_iou"] for e in g)!=0:
            continue
        n[(fold,"zero_legal_yes")]+=1
        todo[c["scene"]].append((fold,uid,q["request_sha256"]))
    for scene,selected in sorted(todo.items()):
        loaded={};checked={}
        _,_,data=signed[selected[0][:2]]
        sm=signed[selected[0][:2]][1]
        mesh=SemanticScene((scenes/sm["scene_path"]).parent,scene)
        def observed(k,uid,arm):
            c,s,d=signed[(k,uid)]
            if s["source"] not in loaded:
                with gzip.open(s["source"],"rt") as stream:
                    loaded[s["source"]]=json.load(stream)["episodes"]
            return frame(c,arm,d,mesh,loaded[s["source"]])
        for fold,uid,request in selected:
            c,s,data=signed[(fold,uid)]
            item=dict(fold=fold,uid=uid,scene=scene,index=c["row_index"],category=c["category"],request=request)
            eligible=[x for x in byscene[scene] if signed[x[1:3]][0]["row_index"]!=c["row_index"]]
            donor=max(eligible,default=None)
            if donor is None:
                result.append(dict(item,status="no_independent_positive_control"));continue
            tag=donor[1:]
            if tag not in checked:
                checked[tag]=observed(*tag)[-1]
            if not checked[tag]["passed"]:
                result.append(dict(item,status="reference_disagrees",reference=tag));continue
            metric,ray,ids,quality=observed(fold,uid,"stay")
            if not quality["passed"]:
                result.append(dict(item,status="frame_disagrees",reference=tag));continue
            with np.load(data/(scene+"_"+str(c["row_index"]))/"stay.npz") as z:
                mask=z["predicted_mask"].astype(bool)
            eligible=mask & np.isfinite(ray) & np.isfinite(metric) & (abs(metric-ray)<=.05) & (ids>=0)
            hist=Counter(int(i) for i in ids[eligible])
            names=Counter()
            for idx,count in hist.items():
                names[mesh.names.get(idx,"unmapped")]+=count
            most=names.most_common(1)
            total=int(mask.sum())
            majority=most[0][0] if most and most[0][1]>total/2 else None
            result.append(dict(item,status="calibrated",reference=tag,quality=quality,
                    pixels=total,usable_pixels=int(eligible.sum()),names=dict(names),majority=majority))
        del mesh,loaded;gc.collect()
    write(out/"audit.json",dict(source_review_protocol_sha=hashlib.sha256((reviews/"protocol.json").read_bytes()).hexdigest(),
        denominator=[dict(fold=k,condition=t,count=v) for (k,t),v in sorted(n.items())],
        accepted_zero_by_status=dict(Counter(x["status"] for x in result)),
        target_surface=[[k,name,n] for (k,name),n in Counter((x["category"],x.get("majority")) for x in result).items()],
        observations=result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","scenes","reviews","out"):
        p.add_argument(n,type=Path)
    p.add_argument("--fresh",type=Path,help="Add a physically measured source panel and score its immutable confirmations")
    a=p.parse_args();run(a.root,a.scenes,a.reviews,a.out,a.fresh)
