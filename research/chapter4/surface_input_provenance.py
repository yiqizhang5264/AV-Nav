"""Quantify whether filled depth or the native flat camera changes verified-surface association."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from depth_camera_filtering import filter_depth
from attested_write import project,association


def read(p):
    return json.loads(p.read_bytes())


def run(live,base,out):
    out.mkdir(exist_ok=False,parents=True)
    cases=live/"review_reuse_cameras01";labels=live/"reuse_surface_comparison01"
    axes=np.array([[0,-1,0],[0,0,1],[-1,0,0]])
    fx=320/np.tan(np.deg2rad(79/2))
    variants=[(a,b) for a in ("raw","filled") for b in ("flat","physical")]
    counts=defaultdict(Counter); records=[]
    for p in sorted(labels.glob("[0-9]*.json")):
        r=read(p)
        if r["status"]!="bound_pair":
            records.append(dict(uid=r["uid"],status=r["status"]));continue
        case=read(cases/p.name);folder=cases/r["uid"].replace(":","_")
        variants_pc={v:[] for v in variants}
        meta=[]
        for arm in ("original_review","unreviewed_write"):
            b=case["branches"][arm]
            with np.load(folder/(arm+".npz")) as z:
                mask=z["predicted_mask"].astype(bool);dep=(z["depth"].clip(.5,5)-.5)/4.5
            filt=filter_depth(dep,blur_type=None)
            holes=mask & (dep==0)
            counted=int(np.sum(holes & (filt>0)&(filt<1)))
            meta.append(dict(mask=int(mask.sum()),raw_zero=int(holes.sum()),filled_measured=counted))
            w,x,y,z=b["rotation"]
            for a,g in variants:
                tf=np.eye(4);tf[:3,:3]=Rotation.from_quat([x,y,z,w]).as_matrix()@axes
                tf[:3,3]=b["position"]
                if g=="flat":tf[1,3]=0.
                variants_pc[(a,g)].append(project(dep if a=="raw" else filt,mask,tf,.5,5,fx,fx))
        item=dict(uid=r["uid"],status=r["status"],frames=meta,association={})
        for v,pts in variants_pc.items():
            tag="/".join(v)
            hit,ab,ba=association(*pts)
            if v[0]=="filled" and hit!=r[v[1]]["same"]:
                raise ValueError("Could not reproduce documented old verdict")
            item["association"][tag]=dict(linked=hit,ab=ab,ba=ba)
            query=not (hit or r["exact_request"])
            accept=not query or r["endpoint_review"]=="yes"
            counts[tag].update(dict(query=int(query),accept=int(accept)))
            if accept:counts[tag][r["endpoint_mask"]]+=1
        records.append(item)
    physical=[]
    if base is not None:
        for row in map(json.loads,(base/"endpoints/outcomes.jsonl").read_text().splitlines()):
            for arm,b in row["branches"].items():
                if not b["achieved"] or not b["detections"]:continue
                with np.load(base/"endpoints"/(row["scene"]+"_"+str(row["row_index"]))/(arm+".npz")) as z:
                    raw=(z["depth"].clip(.5,5.)-.5)/4.5;mask=z["predicted_mask"].astype(bool)
                smoothed=filter_depth(raw,blur_type=None)
                holes=mask&(raw==0)
                physical.append(dict(uid=row["row_sha256"],arm=arm,mask=int(mask.sum()),raw_zero=int(holes.sum()),
                    filled_measured=int(np.sum(holes & (smoothed>0) & (smoothed<1)))))
    (out/"audit.json").write_text(json.dumps(dict(counts=counts,history=records,fresh_physical=physical),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("live",type=Path)
    p.add_argument("out",type=Path);p.add_argument("--fresh",type=Path)
    a=p.parse_args();run(a.live,a.fresh,a.out)
