"""Test mask-boundary adaptive refinement against an equal-cell control in the next physical view."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from review_reuse_cameras import rotation
from source_pair import ROOT,digest,save
from summarize_review_transfer import GROUPS


F=320/np.tan(np.deg2rad(79/2))


def camera(folder,k,frame):
    with np.load(folder/(k+".npz"),allow_pickle=False) as a:
        z=a["depth"];m=a["predicted_mask"].astype(bool)
    return dict(depth=z,mask=m,r=rotation(frame["rotation"]),eye=np.asarray(frame["position"]))


def physical(c):
    d=c["depth"]
    y,x=np.where(c["mask"]&np.isfinite(d)&(d>.5)&(d<5))
    i=np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int);x,y=x[i],y[i];z=d[y,x]
    p=np.column_stack(((x-320)*z/F,(240-y)*z/F,-z))@c["r"].T+c["eye"]
    return p


def project(points,c):
    cam=(points-c["eye"])@c["r"]
    z=-cam[:,2]
    x=np.rint(320+F*cam[:,0]/np.maximum(z,1e-6)).astype(int)
    y=np.rint(240-F*cam[:,1]/np.maximum(z,1e-6)).astype(int)
    inside=(z>.5)&(z<5)&(x>=0)&(x<640)&(y>=0)&(y<480)
    return x.clip(0,639),y.clip(0,479),z,inside


def visible(points,c):
    x,y,z,ok=project(points,c);measured=c["depth"][y,x]
    return ok & c["mask"][y,x] & np.isfinite(measured) & (measured>.5) & (measured<5) & (abs(measured-z)<=np.maximum(.10,.03*z))


def build(points,a,origin,rot,uid):
    local=(points-origin)@rot
    # Both grids share face boundaries. Child centres sit at +/- one quarter of a parent width.
    keys=np.floor(local/.25+.5).astype(np.int64)
    parents,orig_to_p=np.unique(keys,axis=0,return_inverse=True)
    child_keys=np.floor((local+.125)/.125).astype(np.int64)
    children,orig_to_c=np.unique(child_keys,axis=0,return_inverse=True)
    parent_xyz=parents*.25@rot.T+origin
    child_xyz=((children+.5)*.125-.125)@rot.T+origin
    n=len(parents)
    # Number of occupied children, independent of how many rays shared the same child.
    cp=np.unique(np.column_stack((orig_to_p,orig_to_c)),axis=0)
    increments=np.bincount(cp[:,0],minlength=n)-1
    x,y,z,ok=project(parent_xyz,a)
    edge=cv2.distanceTransform(np.pad(a["mask"].astype(np.uint8),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1][y,x]
    # Prioritize a parent whose projected centre lies outside the mask or near the contour,
    # relative to its projected cell width. Use A only. Missing camera support also ranks first.
    normalized=edge*np.maximum(z,.5)/(.25*F)
    normalized[~(ok&a["mask"][y,x])]=-1.
    hashes=[hashlib.sha256((uid+"/"+",".join(map(str,k))).encode()).digest() for k in parents]
    order=sorted(range(n),key=lambda i:(normalized[i],hashes[i]))
    adaptive=set();budget=n
    for i in order:
        if increments[i]<=budget:
            adaptive.add(i);budget-=int(increments[i])
    # Precisely match each child's incremental cost histogram; no outcome-dependent seeds.
    pools=defaultdict(list)
    for i,cost in enumerate(increments):pools[int(cost)].append(i)
    needed=Counter(int(increments[i]) for i in adaptive)
    control=set()
    for cost,num in needed.items():
        control.update(sorted(pools[cost],key=lambda i:hashes[i])[:num])
    def rep(chosen):
        selected=np.asarray([i in chosen for i in range(n)])
        coords=np.where(selected[orig_to_p,None],child_xyz[orig_to_c],parent_xyz[orig_to_p])
        return coords,int(n+np.sum(increments[selected]))
    reps={"uniform25":(parent_xyz[orig_to_p],n),"uniform12.5":(child_xyz[orig_to_c],len(children)),
          "adaptive":rep(adaptive),"equal_cost_hash":rep(control)}
    if reps["adaptive"][1]!=reps["equal_cost_hash"][1] or reps["adaptive"][1]>2*n:
        raise ValueError("Storage budget was not matched")
    return reps,len(adaptive),len(adaptive.symmetric_difference(control))


def run(base,out):
    out.mkdir(exist_ok=False,parents=True);cv2.setNumThreads(1)
    census=base/"review_transfer_census01/rows.json"
    labels={q["uid"]:q for q in json.loads(census.read_text())}
    save(out/"design.json",dict(census=digest(census),code=digest(Path(__file__)),
       scope="All 342 previously bound first-review / later-write cameras. From A only, construct a mask-specific 25cm grid of observed surfaces in the initial body frame. Refine occupied parents near A's angular mask boundary to 12.5cm children while adding at most one extra occupied cell per original occupied parent in total. Compare full 25cm/12.5cm grids and an outcome-blind salted-hash parent selection with identical extra-cell histogram in every episode. Zero-cost children are permitted in both active arms. Score in B only after representations are fixed. Per A ray, reference positive means its *unquantized measured surface* projects to B's current mask with measured depth agreement max(10cm,3%). Positive predictions use the exact same test on stored centres; false matches, loss of matches, equal-episode error, storage and known same/different instance strata. Target of this test is transfer of physical mask support, not final ObjectNav SR or room labels."))
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        meta={q["episode_uid"]:q for q in csv.DictReader(f)}
    rows=[];stats=defaultdict(list)
    for g,(reg,cam,_,_) in GROUPS.items():
        for i,q in enumerate(json.loads((base/reg/"physical_registration.json").read_text())["rows"]):
            uid=q["uid"];lab=labels[uid]
            if lab["status"]!="bound_pair":continue
            src=json.loads((base/cam/f"{i:03d}_{uid.replace(':','_')}.json").read_text())
            folder=base/cam/uid.replace(":","_")
            a,b=[camera(folder,k,src["branches"][k]) for k in ("original_review","unreviewed_write")]
            points=physical(a);r=dict(uid=uid,group=g,scene=lab["scene"],role=lab["after"]["role"],n=len(points))
            rows.append(r)
            if not len(points):continue
            qr=json.loads(meta[uid]["start_rotation_json"]);rs=rotation([qr[3],*qr[:3]])
            pos=np.asarray(json.loads(meta[uid]["start_position_json"]))
            reps,refined,changed=build(points,a,pos,rs,uid)
            ref=visible(points,b);truth_a=lab["before"]["legal_instance"];truth_b=lab["after"]["legal_instance"]
            identity="matched_same_legal" if truth_a is not None and truth_a==truth_b else "different_dominant" if lab["relation"]=="different" else "other"
            r.update(positive=int(ref.sum()),identity=identity,refined=refined,different_parents=changed,arms={})
            for arm,(coords,count) in reps.items():
                pred=visible(coords,b)
                z=dict(cells=count,fp=int(np.count_nonzero(pred&~ref)),fn=int(np.count_nonzero(~pred&ref)),n=len(ref))
                r["arms"][arm]=z
                for part in ("all",g,identity):
                    stats[part+"/"+arm].append(z)
    summary={}
    for k,vals in stats.items():
        summary[k]=dict(n=len(vals),cells=sum(x["cells"] for x in vals),rays=sum(x["n"] for x in vals),
             fp=sum(x["fp"] for x in vals),fn=sum(x["fn"] for x in vals),
             mean_frame_error=float(np.mean([(x["fp"]+x["fn"])/x["n"] for x in vals])))
    differences=defaultdict(list)
    for q in rows:
        if "arms" not in q:continue
        a,b=(q["arms"][k] for k in ("adaptive","equal_cost_hash"))
        differences[q["scene"]].append((a["fp"]+a["fn"]-b["fp"]-b["fn"])/q["n"])
    mat=np.asarray([[sum(x),len(x)] for x in differences.values()])
    samples=mat[np.random.default_rng(834).integers(len(mat),size=(5000,len(mat)))].sum(axis=1)
    save(out/"rows.json",rows)
    save(out/"summary.json",dict(registered=len(rows),source_with_raw=sum("arms" in q for q in rows),metrics=summary,
         equal_cost_error_delta=float(mat[:,0].sum()/mat[:,1].sum()),
         scene_cluster95=np.quantile(samples[:,0]/samples[:,1],[.025,.975]).tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.base,a.out)
