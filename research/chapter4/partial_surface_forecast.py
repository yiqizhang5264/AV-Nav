"""Predict observable partial surfaces using only the initial cue RGB-D and planned actions.

The low-resolution predicted image contains nearest reconstructed source scene
returns and first returns from a hypothetical continuation of the source mask.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from source_views import plan_pose, view_plans


STRIDE = 4
GRID = 8
TOL = .05
F = 320/np.tan(np.deg2rad(79/2))
HEIGHT,WIDTH = 480,640


def sha(data):
    return hashlib.sha256(data).hexdigest()


def valid(depth):
    return np.isfinite(depth) & (depth>=.5) & (depth<=5)


def cloud(depth, stride):
    y,x=np.mgrid[0:HEIGHT:stride,0:WIDTH:stride]
    z=depth[::stride,::stride]
    return np.stack(((x-320)*z/F,(y-240)*z/F,z),axis=2),valid(z)


def extrapolate(xyz, inside, fraction):
    # A source-connected boundary patch gets its last observed tangent.
    # Limit the extension to a fraction of its image extent and 12 lattice units.
    ys,xs=np.where(inside)
    if not len(xs) or not fraction:
        return np.empty((0,3))
    size=np.ptp(xs)+1,np.ptp(ys)+1
    ext=[]
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
        yy,xx=ys-dy,xs-dx
        ok=(yy>=0)&(yy<inside.shape[0])&(xx>=0)&(xx<inside.shape[1])
        y,x=ys[ok],xs[ok]
        ok=inside[y-dy,x-dx]
        y,x=y[ok],x[ok]
        ny,nx=y+dy,x+dx
        mid=(ny>=0)&(ny<inside.shape[0])&(nx>=0)&(nx<inside.shape[1])
        edge=np.ones(len(y),dtype=bool)
        edge[mid]=~inside[ny[mid],nx[mid]]
        p=xyz[y[edge],x[edge]]
        q=xyz[y[edge]-dy,x[edge]-dx]
        tangent=p-q
        # Reject directions across a source depth jump. Physical scale follows
        # the angular spacing of the pixel lattice; the tolerance is shared.
        stable=np.linalg.norm(tangent,axis=1)<=TOL+3*GRID*p[:,2]/F
        steps=min(12,math.ceil(fraction*size[0 if dx else 1]))
        for k in range(1,steps+1):
            ext.append(p[stable]+k*tangent[stable])
    if not ext:
        return np.empty((0,3))
    return np.concatenate(ext)


def project(points, pose, cell=1):
    yaw,dx,dz=pose
    x=points[:,0]-dx
    z=points[:,2]-dz
    axial=x*np.sin(yaw)+z*np.cos(yaw)
    ids=np.flatnonzero(valid(axial))
    u=np.floor((320+F*(x[ids]*np.cos(yaw)-z[ids]*np.sin(yaw))/axial[ids])/cell).astype(int)
    v=np.floor((240+F*points[ids,1]/axial[ids])/cell).astype(int)
    ok=(u>=0)&(u<WIDTH//cell)&(v>=0)&(v<HEIGHT//cell)
    return ids[ok],v[ok]*(WIDTH//cell)+u[ok],axial[ids[ok]]


def source_consistency(extrapolated, depth, mask):
    passing=np.ones(len(extrapolated),dtype=bool)
    idx,pix,z=project(extrapolated,(0,0,0))
    measured=depth.ravel()[pix]
    checked=valid(measured)
    err=measured-z
    free=checked & (err>TOL)
    nonmask_touch=checked & (np.abs(err)<=TOL) & ~mask.ravel()[pix]
    passing[idx[free|nonmask_touch]]=False
    penalty=float(np.maximum(err[checked]-TOL,0).sum()/max(1,len(extrapolated)))
    return passing,penalty


def zbuffer(points, pose):
    _,pix,z=project(points,pose,cell=GRID)
    buf=np.full((HEIGHT//GRID)*(WIDTH//GRID),np.inf)
    np.minimum.at(buf,pix,z)
    return buf


def visible(ext, pose, scene_depth):
    ids,pix,z=project(ext,pose,cell=GRID)
    first=scene_depth.copy()
    np.minimum.at(first,pix,z)
    # Coarse-ray first hit, allow at most 5cm for a finite surface patch.
    kept=z<=first[pix]+TOL
    return ids[kept],pix[kept]


def score(depth,mask,extended):
    scene,ok=cloud(depth,STRIDE)
    scene=scene[ok]
    grid,ok=cloud(depth,GRID)
    obs=mask[::GRID,::GRID]&ok
    plans=view_plans(depth,mask,extended)
    poses={k:plan_pose(seq) for k,seq in plans.items()}
    scenes={k:zbuffer(scene,p) for k,p in poses.items()}
    out={k:dict(naive_novelty=0.,consistent_novelty=0.) for k in plans}
    weights=[]
    scores=[]
    full=[]
    for fraction in (0.,.25,.50):
        extra=extrapolate(grid,obs,fraction)
        passing,penalty=source_consistency(extra,depth,mask)
        weights.append(math.exp(-penalty/TOL))
        full.append(dict(fraction=fraction,proposed=len(extra),survived=int(passing.sum()),penalty_m=penalty))
        options={}
        for tag,points in (("naive_novelty",extra),("consistent_novelty",extra[passing])):
            already,_=visible(points,poses["stay"],scenes["stay"])
            seen=np.zeros(len(points),dtype=bool);seen[already]=True
            for k,p in poses.items():
                ids,pixels=visible(points,p,scenes[k])
                new_pixels=np.unique(pixels[~seen[ids]]).size
                options.setdefault(k,{})[tag]=new_pixels
        scores.append(options)
    for k in plans:
        out[k]["naive_novelty"]=float(np.mean([s[k]["naive_novelty"] for s in scores]))
        out[k]["consistent_novelty"]=float(np.average([s[k]["consistent_novelty"] for s in scores],weights=weights))
        for metric in ("naive_novelty","consistent_novelty"):
            out[k][metric+"_per_cost"]=out[k][metric]/(1+len(plans[k]))
    choices={m:min(out,key=lambda k:(-out[k][m],len(plans[k]),k)) for m in out["stay"]}
    return dict(scores=out,choices=choices,hypotheses=full,weight=weights,commands=plans)


def main(args):
    protocol=json.loads((args.run/"protocol.json").read_bytes())
    if not (args.run/"complete.json").is_file():
        raise ValueError("Incomplete run")
    results=[]
    for r in protocol["samples"]:
        directory=args.run/(r["scene"]+"_"+str(r["row_index"]))
        if not (directory/"result.json").is_file():
            raise ValueError("Unfinished episode")
        if not (directory/"before_branches.json").is_file():
            results.append(dict(uid=r["row_sha256"],triggered=False))
            continue
        source=json.loads((directory/"before_branches.json").read_bytes())
        if source["uid"]!=r["row_sha256"]:
            raise ValueError("Source episode mismatch")
        with np.load(directory/"stay.npz",allow_pickle=False) as z:
            depth,mask=z["depth"],z["predicted_mask"].astype(bool)
        if sha(mask.tobytes())!=source["source_mask_sha256"]:
            raise ValueError("Source mask checksum mismatch")
        measured=score(depth,mask,protocol.get("extended",False))
        results.append(dict(uid=r["row_sha256"],triggered=True,source_rgb=source["source_rgb_sha256"],
                            source_depth_sha256=sha(depth.tobytes()),**measured))
    final=dict(schema=1,manifest_sha256=protocol["manifest_sha256"],fold=protocol["folds"],
               implementation=sha(Path(__file__).read_bytes()),rows=results)
    with args.output.open("x",encoding="utf-8") as handle:json.dump(final,handle,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    main(p.parse_args())
