"""Lock source-only ray importance and two executable-view rankings, without endpoint reads."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt,minimum_filter
from scipy.spatial import cKDTree
from scipy.special import expit

from range_source_identity import ARCHIVE, verified
from ray_relay import FOCAL,INVERSE_DEPTH,clear_motion,measured_obstacles,nominal,source_plans
from range_surface_owners import FOLDS
from voxel_context_source import digest,put


ARMS=("flat","center","center_rgb","center_rgb_range")
COLLECTOR="c1f089f1184669c8466f5692d556239a48172a6b139c101ac518cae662a83237"
RULES=dict(center="eroded-pixel Euclidean boundary distance divided by maximum distance",
       prior="0.25+0.50*normalized_center; all variants renormalize total saturated weight within frame",
       appearance="upper quartile of mask distance vs outside within one effective object radius",
       proximity="nearest eight anchors per side, spatial Gaussian sigma=max(3px,half effective mask radius)",
       color_scale_lab=15.,depth_scale_m=1.,prior_mass=.05,top_fraction=.25,
       primary="Per-source weighted probability of belonging to the originally matched legal instance among confidently attributed rays. Keep unmapped fractions and legal/partial/zero counts.",
       camera="Source-only pre-existing relay and full 14 candidate command generators. Same measured obstacle check. Action utility is expected reliable in-FOV surface mass/(1+commands); ties choose shortest then name.",
       ownership="Unsupervised source-only. No semantic mesh or privileged distance beyond 5m enters any candidate score.")


def kernel(query, anchors, lab, sigma, norm=None):
    if not len(anchors):
        return np.zeros(len(query))
    # Points and colors are indexed in y,x. Anchors are measured from the source.
    distance,idx=cKDTree(anchors).query(query,k=min(9,len(anchors)))
    if distance.ndim==1:
        distance,idx=distance[:,None],idx[:,None]
    coords=anchors[idx]
    delta=lab[coords[:,:,0],coords[:,:,1]]-lab[query[:,0],query[:,1]][:,None]
    weight=np.exp(-.5*(distance/sigma)**2-np.sum(delta**2,axis=2)/(2*15.**2))
    if norm is not None:
        z=.5+4.5*norm[coords[:,:,0],coords[:,:,1]]
        weight*=np.exp(-.5*((5-z)/1.)**2)
    nonself=(distance>0)&(np.cumsum(distance>0,axis=1)<=8)
    return (weight*nonself).sum(axis=1)/np.maximum(1,nonself.sum(axis=1))


def importance(rgb,norm,mask):
    import cv2
    inter=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
    capped=inter&(norm==1.)
    coords=np.argwhere(capped)
    if not len(coords):
        return inter,coords,np.empty((len(ARMS),0))
    lab=cv2.cvtColor(rgb.astype(np.float32)/255.,cv2.COLOR_RGB2LAB)
    distance=distance_transform_edt(mask)
    radius=np.sqrt(mask.sum()/np.pi)
    sigma=max(3.,.5*radius)
    center=.25+.5*distance[capped]/max(1.,distance[mask].max())
    core=mask & (distance>=np.quantile(distance[mask],.75))
    shell=(~mask)&(distance_transform_edt(~mask)<=max(3.,radius))
    # Independent deterministic anchor lattice avoids using the centre query
    # as an appearance sample when it falls on the same lattice position.
    grid=np.indices(mask.shape)
    lattice=(grid[0]%3==1)&(grid[1]%3==1)
    def groups(a,b,z=None):
        scores=[]
        for region in (a,b):
            ss=region&lattice
            scores.append(kernel(coords,np.argwhere(ss),lab,sigma,z))
        return np.log(.05+scores[0])-np.log(.05+scores[1])
    color=groups(core,shell)
    measured=(norm>0)&(norm<1.)
    physical=groups(inter&measured,shell&measured,norm)
    prior=np.log(center/(1.-center))
    weights=np.stack([np.ones(len(coords)),center,expit(prior+color),expit(prior+color+physical)])
    return inter,coords,weights/weights.mean(axis=1,keepdims=True)


def action_support(norm,yy,xx,sequence):
    if not len(yy):
        return np.empty(0,dtype=float)
    d=norm[yy,xx,None]
    z=np.where(d==1,INVERSE_DEPTH[None,:],.5+4.5*d)
    yaw,tx,tz=nominal(sequence)
    x=(xx[:,None]-320)*z/FOCAL-tx
    y=(yy[:,None]-240)*z/FOCAL
    rz=x*np.sin(yaw)+(z-tz)*np.cos(yaw)
    rx=x*np.cos(yaw)-(z-tz)*np.sin(yaw)
    with np.errstate(divide="ignore",invalid="ignore"):
        u=320+FOCAL*rx/rz;v=240+FOCAL*y/rz
    return ((d>0)&(rz>.5)&(rz<=4.75)&(u>=0)&(u<640)&(v>=0)&(v<480)).mean(axis=1)/(1.+len(sequence))


def rankings(norm,mask,inter,coords,weights,plan_sets):
    yy,xx=np.nonzero(inter)
    take=np.linspace(0,len(xx)-1,min(1024,len(xx)),dtype=int)
    yy,xx=yy[take],xx[take]
    all_weights=np.ones((len(ARMS),len(xx)))
    if len(coords):
        table=np.full(mask.shape,-1,dtype=int)
        table[coords[:,0],coords[:,1]]=np.arange(len(coords))
        index=table[yy,xx]
        sat=index>=0
        if sat.any():
            chosen=weights[:,index[sat]]
            all_weights[:,sat]=chosen/chosen.mean(axis=1,keepdims=True)
    obs=measured_obstacles(norm)
    cache={}
    for plans in plan_sets.values():
        for seq in plans.values():
            key=tuple(seq)
            if key in cache:continue
            safe=clear_motion(obs,seq)
            if not len(yy):
                cache[key]=(safe,np.zeros(len(ARMS)))
                continue
            returned=action_support(norm,yy,xx,seq)
            value=(all_weights @ returned)/all_weights.sum(axis=1)
            cache[key]=(safe,value)
    chosen={}
    for pool,plans in plan_sets.items():
        choices={}
        for i,model in enumerate(ARMS):
            safe=[k for k,v in plans.items() if cache[tuple(v)][0]]
            winner=min(safe,key=lambda k:(-round(cache[tuple(plans[k])][1][i],12),len(plans[k]),k))
            choices[model]=dict(name=winner,commands=plans[winner],value=float(cache[tuple(plans[winner])][1][i]))
        chosen[pool]=choices
    return chosen


def main(a):
    verified(a.collector,COLLECTOR)
    spec=importlib.util.spec_from_file_location("camera_source",a.collector)
    source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
    # The fixed collector sets numpy in its CLI entry point after parsing.
    source.np=np
    a.out.mkdir(exist_ok=False,parents=True)
    put(a.out/"protocol.json",RULES)
    rows=[]
    for fold,(suffix,_) in FOLDS.items():
        path=a.runs/("ch4_source_views_20261211_"+suffix)
        verified(path/"protocol.json",ARCHIVE[fold][0])
        for ep in json.loads((path/"protocol.json").read_text())["samples"]:
            uid=ep["row_sha256"]
            folder=path/f"{ep['scene']}_{ep['row_index']}"
            row=dict(uid=uid,fold=fold,scene=ep["scene"],category=ep["category"],row_index=ep["row_index"])
            rows.append(row)
            if not (folder/"before_branches.json").is_file():
                row["status"]="no_source"
                continue
            orig=json.loads((folder/"before_branches.json").read_text())
            if orig["prefix"][-1]["target_boxes"][0]["confidence"]>=.8:
                row["status"]="strong"
                continue
            rgb=np.asarray(Image.open(folder/"stay.png").convert("RGB"))
            with np.load(folder/"stay.npz") as z:
                mask=z["predicted_mask"]
                norm=(np.clip(z["depth"],.5,5.)-.5)/4.5
            if digest(rgb.tobytes())!=orig["source_rgb_sha256"] or digest(mask.tobytes())!=orig["source_mask_sha256"]:
                raise ValueError("Source RGB/mask identities changed")
            inter,coords,weights=importance(rgb,norm,mask)
            row.update(status="weak",n_saturated=len(coords),n_inner=int(inter.sum()))
            if len(coords):
                p=a.out/(uid+".npz")
                np.savez_compressed(p,yx=coords,weights=weights.astype(np.float32))
                row["ray_sha"]=digest(p.read_bytes())
            measured=np.where((norm>0)&(norm<1),.5+4.5*norm,np.nan)
            row["choices"]=rankings(norm,mask,inter,coords,weights,
                dict(relay=source_plans(mask),camera14=source.view_plans(measured,mask,True)))
    put(a.out/"rows.json",rows)
    put(a.out/"seal.json",dict(n=len(rows),forecast_sha=digest((a.out/"rows.json").read_bytes()),
                               protocol_sha=digest((a.out/"protocol.json").read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("out","runs","collector"):p.add_argument("--"+field,type=Path,required=True)
    main(p.parse_args())
