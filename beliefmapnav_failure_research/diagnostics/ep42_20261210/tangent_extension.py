"""Retrospective fixed coarse outline extension; uses the source depth/mask, no shape training."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from deterministic_gate import ideal_action_pose, original_clouds, project, sha, write_new


LENGTHS_M = (0., .25, .50, 1.)
INTERVAL_M = .05


def boundary_tangents(depth, mask, cfg):
    """Link a boundary patch and one patch 24 px inwards along the same row or column."""
    h, w = depth.shape
    f = cfg["focal"]
    out = {}
    for side in ("left", "bottom", "right", "top"):
        horizontal = side in ("left","right")
        bound = (0 if side in ("left","top") else (w-1 if horizontal else h-1))
        inward = (1 if side in ("left","top") else -1)
        tangents = []
        for c in range(0, h if horizontal else w, 3):
            xx, yy = (bound,c) if horizontal else (c,bound)
            if not mask[yy,xx]:
                continue
            def patch(depths):
                axis=bound+inward*depths
                u,v=(axis, np.full_like(axis,c)) if horizontal else (np.full_like(axis,c),axis)
                z=depth[v,u]
                valid=mask[v,u] & np.isfinite(z) & (z>=cfg["min_depth"]) & (z<=cfg["max_depth"])
                if valid.sum()<4:
                    return None
                u,v,z=u[valid],v[valid],z[valid]
                return np.median(np.column_stack(((u-w//2)*z/f,(v-h//2)*z/f,z)),axis=0)
            edge=patch(np.arange(0,7))
            inner=patch(np.arange(24,31))
            if edge is None or inner is None:
                continue
            delta=edge-inner
            norm=np.linalg.norm(delta)
            if norm>1e-8:
                tangents.append(np.stack([edge, delta/norm]))
        if tangents:
            out[side]=np.stack(tangents)
    if not out:
        raise ValueError("No supported truncated edge")
    return out


def extended(tangents, length, depth, cfg):
    if length == 0:
        return np.empty((0,3))
    pts=np.concatenate(list(tangents.values()))
    steps=np.arange(1,round(length/INTERVAL_M)+1)*INTERVAL_M
    vertices=(pts[:,0,None,:]+pts[:,1,None,:]*steps[None,:,None]).reshape(-1,3)
    good,x,y,z=project(vertices,np.zeros(3),0,cfg)
    # Drop hypothesized points conflicting with a valid measured free ray. Side/back unknown.
    conflict=np.zeros(len(vertices),dtype=bool)
    ids=np.flatnonzero(good)
    d=depth[y[ids],x[ids]]
    conflict[ids]=np.isfinite(d)&(d>=cfg["min_depth"])&(d<=cfg["max_depth"])&(z[ids]<d-.03)
    return vertices[~conflict]


def model_gate(pose, sparse, cloud, scene_z, cfg):
    pos,yaw=pose
    h,w=cfg["height"],cfg["width"]
    good,x,y,z=project(cloud,pos,yaw,cfg)
    ids=np.flatnonzero(good)
    ids=ids[z[ids]>=cfg["min_depth"]]
    buffer=scene_z.copy()
    np.minimum.at(buffer, y[ids]*w+x[ids], z[ids])
    # Source measured points share this depth buffer; model-supported occlusion is included.
    source_ok,sx,sy,sz=project(sparse,pos,yaw,cfg)
    src=np.flatnonzero(source_ok)
    src=src[sz[src]<=buffer[sy[src]*w+sx[src]]+.03]
    visible=ids[z[ids]<=buffer[y[ids]*w+x[ids]]+.03]
    pts=np.concatenate((sparse[src],cloud[visible]))
    return (float(np.linalg.norm(pts-pos,axis=1).min()) if len(pts) else None, len(src)/len(sparse))


def predict(args):
    cfg_and_plans=json.loads(args.plans.read_text())
    cfg=cfg_and_plans["camera"]
    with np.load(args.depth,allow_pickle=False) as arrays:
        d=arrays["depth"].squeeze()
    mask=np.asarray(Image.open(args.mask).convert("L"))!=0
    scene,sparse=original_clouds(d,mask,cfg)
    lines=boundary_tangents(d,mask,cfg)
    clouds={length:extended(lines,length,d,cfg) for length in LENGTHS_M}
    views=[]
    for plan in cfg_and_plans["plans"]:
        name,actions=plan["name"],plan["actions"]
        pos,yaw=ideal_action_pose(actions)
        good,x,y,z=project(scene,pos,yaw,cfg)
        w,h=cfg["width"],cfg["height"]
        buf=np.full(w*h,np.inf)
        np.minimum.at(buf, y[good]*w+x[good],z[good])
        res={}
        for length,cloud in clouds.items():
            nearest,fraction=model_gate((pos,yaw),sparse,cloud,buf,cfg)
            gate=(nearest>=1.) if nearest is not None else None
            res[str(length)]=dict(nearest_m=nearest,source_visible_fraction=fraction,
                                  range_gate=gate,qualified=(gate is True and fraction>=.5))
        views.append(dict(name=name,actions=actions,models=res,
                          passes_all=all(v["qualified"] for v in res.values())))
    def rank(ss):
        return [r["name"] for r in sorted(ss,key=lambda x:(len(x["actions"]),-min(
            k["source_visible_fraction"] for k in x["models"].values()),x["name"]))]
    per_model_rank={}
    for length in LENGTHS_M:
        k=str(length)
        per_model_rank[k]=[r["name"] for r in sorted((r for r in views if r["models"][k]["qualified"]),
            key=lambda x:(len(x["actions"]),-x["models"][k]["source_visible_fraction"],x["name"]))]
    write_new(args.output,dict(
        uid="p53SfW6mjZe:42",t=262,input_hashes={p.name:sha(p) for p in (args.plans,args.depth,args.mask)},
        disclosure="Coarse sensitivity analysis designed after seeing measured-surface residuals for this episode. Fixed four lengths before computing predictions. No future data/ground-truth enters scores, no independent validation. This is not Zhu's stochastic model.",
        design="Directions come from matched depth patches at 0..6 and 24..30 image pixels inwards from each actually truncated mask edge (every third scanline). Extrapolate 3-D secant in 0.05-m steps for each of 0, 0.25, 0.50, 1 m; discard conflicts with measured free rays. Unknown geometry, detection response and full collision map are not estimated. Rank by all hypotheses passing 1-m gate and preserving >=half known cluster in view, then action count.",
        boundary_row_counts={s:len(v) for s,v in lines.items()}, hypothesis_added_points={str(k):len(v) for k,v in clouds.items()},
        model_rankings=per_model_rank, robust_ranking=rank(r for r in views if r["passes_all"]), plans=views))


def evaluate(args):
    p=json.loads(args.forecast.read_text())
    e=json.loads(args.measured.read_text())
    lab={r["name"]:r for r in e["measured"]}
    report={}
    for length,names in list(p["model_rankings"].items())+[("all",p["robust_ranking"])]:
        outcomes=[]
        for r in p["plans"]:
            actual=lab[r["name"]]["actual_inner_gate_if_accepted"]
            votes=[v["range_gate"] for v in r["models"].values()]
            predicted=(None if all(v is None for v in votes) else all(v is True for v in votes)) if length=="all" else r["models"][length]["range_gate"]
            if actual is not None and predicted is not None:
                outcomes.append([r["name"],predicted,actual])
        report[length]=dict(gate_agreement=sum(b==c for _,b,c in outcomes),gate_comparable=len(outcomes),
                            true_pass=[n for n,b,c in outcomes if b and c],
                            false_pass=[n for n,b,c in outcomes if b and not c],
                            false_fail=[n for n,b,c in outcomes if not b and c],
                            true_fail=[n for n,b,c in outcomes if not b and not c],
                            ranked=names, feasible_and_admitted=sum(lab[n]["actual_policy_admits_if_vqa_yes"] for n in names),
                            selected_if_any=lab[names[0]] if names else None)
    write_new(args.output,dict(source_sha256=sha(args.forecast),measured_sha256=sha(args.measured),summary=report))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sp=ap.add_subparsers(dest="mode",required=True)
    for mode,flags in (("predict",("depth","mask","plans","output")),("compare",("forecast","measured","output"))):
        p=sp.add_parser(mode)
        for f in flags:
            p.add_argument("--"+f,type=Path,required=True)
    a=ap.parse_args()
    {"predict":predict,"compare":evaluate}[a.mode](a)
