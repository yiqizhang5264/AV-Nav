"""Test whether uncertainty at the voxel boundary helps transfer a review between two real object masks."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from review_reuse_cameras import rotation
from source_pair import digest,save
from summarize_review_transfer import GROUPS


def sample(folder,arm,obs,width):
    with np.load(folder/(arm+".npz"),allow_pickle=False) as z:
        mask=z["predicted_mask"].astype(np.uint8);dep=z["depth"]
    y,x=np.where((mask!=0)&np.isfinite(dep)&(dep>.5)&(dep<5))
    if len(y)<24:return None
    ix=np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int)
    x,y=x[ix],y[ix]
    # Match arithmetic of the deployed projector on the unchanged valid raw sensor pixels.
    z=.5+((dep[y,x].clip(.5,5.)-.5)/4.5)*4.5
    f=320/np.tan(np.deg2rad(79/2))
    camera=np.column_stack(((x-320)*z/f,(240-y)*z/f,-z))
    points=camera@rotation(obs["rotation"]).T+np.asarray(obs["position"])
    edge=cv2.distanceTransform(np.pad(mask,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1][y,x]
    # ||pi(p+d)-pi(p)|| <= (f+||u-c||)*r/(z-r), for ||d|| <= half cube diagonal r.
    r=width*np.sqrt(3)/2
    radius=(f+np.hypot(x-320,y-240))*r/(z-r)+np.sqrt(2.)
    return points,np.minimum(1.,edge/radius),edge>radius


def support(a,b,kind):
    if a is None or b is None:return False,0.,0.
    points,wa,ha=a
    dest,wb,hb=b
    if kind=="guaranteed":
        points=points[ha];dest=dest[hb]
        if min(len(points),len(dest))<24:return False,0.,0.
    close_ab=cKDTree(dest).query(points)[0]<=.10
    close_ba=cKDTree(points).query(dest)[0]<=.10
    if kind=="soft":
        ab=float(np.average(close_ab,weights=wa));ba=float(np.average(close_ba,weights=wb))
    else:
        ab=float(close_ab.mean());ba=float(close_ba.mean())
    return min(ab,ba)>=.10 and max(ab,ba)>=.30,ab,ba


def run(base,out):
    out.mkdir(exist_ok=False,parents=True);cv2.setNumThreads(1)
    labels={q["uid"]:q for q in json.loads((base/"review_transfer_census01/rows.json").read_text())}
    old={q["uid"]:q for q in json.loads((base/"depth_provenance01/rows.json").read_text())}
    save(out/"design.json",dict(code=digest(Path(__file__)),raw_reference=digest(base/"depth_provenance01/rows.json"),
        physical_scale=digest(base/"voxel_contour_footprint01/design.json"),
        scope="Exploratory mechanism contrast on all previously registered source-write pairs. Reproduce native association using raw measured depth and actual relative camera height (without tuning). Compare uniform continuous points vs footprint-weighted support vs conservative interior-only support at the 0.25m map cell scale. Same samples, 10-cm neighbors, two-way 10/30% thresholds and fixed follow-up Qwen response. The soft score weights the query-side surface by its mask-boundary distance relative to a conservative projected footprint radius; it is a heuristic, not a calibrated probability. Hard interior requires >=24 original samples at each endpoint. No selection using true categories or outcomes. Report tradeoffs and paired per-case differences, not an online trajectory result."))
    counts=defaultdict(Counter);rows=[]
    for g,(reg,cam,_,assoc) in GROUPS.items():
        for i,c in enumerate(json.loads((base/reg/"physical_registration.json").read_text())["rows"]):
            uid=c["uid"];label=labels[uid];name=f"{i:03d}_{uid.replace(':','_')}.json"
            if label["status"]!="bound_pair":continue
            geo=json.loads((base/assoc/name).read_text());src=json.loads((base/cam/name).read_text())
            folder=base/cam/uid.replace(":","_")
            frames=[sample(folder,k,src["branches"][k],.25) for k in ("original_review","unreviewed_write")]
            item=dict(uid=uid,cohort=g,role=label["after"]["role"],answer=label["after"]["answer"],
                      strong_interior=[(int(np.sum(f[2])),len(f[2])) if f else (0,0) for f in frames],rules={})
            for k in ("uniform","soft","guaranteed"):
                same,ab,ba=support(*frames,k)
                if k=="uniform":
                    ref=old[uid]["arms"]["raw/physical"]
                    if same!=ref["same"] or max(abs(ref["ab"]-ab),abs(ref["ba"]-ba))>1e-8:
                        raise ValueError("Raw geometry failed to reproduce: "+uid)
                query=not same and not geo["exact_request"]
                accept=not query or item["answer"]=="yes"
                item["rules"][k]=dict(associated=same,ab=ab,ba=ba,query=query,accept=accept)
                for group in (g,"all"):
                    t=counts[group+"/"+k];t["calls"]+=int(query);t["accepted/"+item["role"]]+=int(accept)
                    t["associated"]+=int(same)
            rows.append(item)
    changes={}
    for rule in ("soft","guaranteed"):
        z=Counter()
        for q in rows:
            b,c=q["rules"]["uniform"],q["rules"][rule]
            if b["associated"]!=c["associated"]:z["spatial_flips"]+=1
            if b["accept"]!=c["accept"]:z[("extra_accepted/" if c["accept"] else "extra_rejected/")+q["role"]]+=1
        changes[rule]=z
    if len(rows)!=342:raise ValueError("Wrong enrollment")
    save(out/"rows.json",rows);save(out/"summary.json",dict(bound=len(rows),counts=counts,changes=changes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.base,a.out)
