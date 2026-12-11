"""Replay the pinned native visualization routine on identical CPU inputs.

The camera/depth/mask are archived Habitat inputs. The replay point cloud,
room labels and base policy return are fixtures, not a reconstructed policy.
"""
import argparse
import ast
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace
from typing import Any,Dict

import cv2
import numpy as np
import torch

from diagnostic_output import EXPECTED,CollageSink,compact_info


def checksum(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


class ReplayBase:
    def _get_policy_info(self,detections):
        return self.info


def build_native(source, cv):
    t=ast.parse(source.read_text())
    c=next(x for x in t.body if isinstance(x,ast.ClassDef) and x.name=="BaseITMPolicy")
    f=next(x for x in c.body if isinstance(x,ast.FunctionDef) and x.name=="_get_policy_info")
    # Preserve the exact AST, including its super() cell, while bypassing
    # Habitat model and sensor initialization. Tracking parent is explicit.
    c.body=[f];c.bases=[ast.Name(id="ReplayBase",ctx=ast.Load())]
    tree=ast.fix_missing_locations(ast.Module(body=[c],type_ignores=[]))
    g=dict(ReplayBase=ReplayBase,ObjectDetections=object,Dict=Dict,Any=Any,torch=torch,np=np,cv2=cv,os=os,itertools=itertools)
    exec(compile(tree,str(source),"exec"),g)
    return g["BaseITMPolicy"]


def make_slam(depth,mask,category,count,empty_room):
    ys,xs=np.where(mask & (depth>.5) & (depth<5))
    use=np.linspace(0,len(xs)-1,min(len(xs),count)).astype(int)
    z=depth[ys[use],xs[use]]
    px=np.array([(xs[use]-320)*z/320,z,(240-ys[use])*z/320],dtype=np.float32).T
    coords=torch.from_numpy(np.round(px/.075)*.075)
    values=torch.from_numpy((z-z.min())/(np.ptp(z)+1e-5))
    rc=coords[:0] if empty_room else coords
    return SimpleNamespace(_camera_positions=[np.array([0.,0.]),np.array([.25,0.]),np.array([.25,.25])],
        _last_camera_yaw=.5236,get_uninspected_points=lambda *args:(coords,values,values,values,[],rc,
            torch.full((len(rc),),category,dtype=torch.long)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("deployment",type=Path);p.add_argument("snapshot",type=Path)
    p.add_argument("background_jpg",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    for k,h in EXPECTED.items():
        src=a.deployment/(k.replace(".","/")+".py")
        if hashlib.sha256(src.read_bytes()).hexdigest()!=h:raise RuntimeError("changed "+k)
    f=a.deployment/"vlfm/mapping/traj_visualizer.py"
    sp=importlib.util.spec_from_file_location("exact_traj_for_audit",f)
    vis=importlib.util.module_from_spec(sp);sp.loader.exec_module(vis)
    with np.load(a.snapshot.with_suffix(".npz")) as z: depth=z["depth"];mask=z["predicted_mask"].astype(bool)
    rgb=cv2.cvtColor(cv2.imread(str(a.snapshot.with_suffix(".png"))),cv2.COLOR_BGR2RGB)
    bg=cv2.imread(str(a.background_jpg))[:,1333:2333].copy()
    assert bg.shape==(1000,1000,3)
    cv2.setNumThreads(1);torch.set_num_threads(1)
    output=[]
    for variant,n,empty in (("no_embeddings",0,False),("cloud_128",128,False),("cloud_1024",1024,False),("empty_room",128,True)):
        for iteration in range(6):
            # Rotate order to avoid always warming the same mode.
            order=("native","sink","compact")
            for mode in order[iteration%3:]+order[:iteration%3]:
                sink=CollageSink(cv2)
                cls=build_native(a.deployment/"vlfm/policy/itm_policy.py",cv2 if mode=="native" else sink)
                q=cls();q._visualize=True;q.room_coords=None;q.room_categories=None
                q._target_object="bed";q._last_goal=np.zeros(2);q.mode="explore"
                q._circle_marker_radius=5;q._circle_marker_thickness=2;q._frontier_color=(0,0,0);q.gain_dict={}
                q._objects_attributes_dict={"bed":[["bed"]]};q._observations_cache={"frontier_sensor":np.empty((0,2))}
                q.attributes_embeddings=None if n==0 else 1;q.room_embedding=None;q.query_probability=[]
                q.slam=make_slam(depth,mask,1,max(n,1),empty)
                q._traj_vis=vis.TrajectoryVisualizer(np.array([500,500]),20.)
                q.step_num=0;q.task_num=1;q.result_path=a.out/variant/mode
                q.info=dict(annotated_rgb=rgb,obstacle_map=bg)
                by=q._get_policy_info if mode!="compact" else lambda det:compact_info(ReplayBase,q,det,sink)
                t=time.perf_counter();info=by(None);elapsed=time.perf_counter()-t
                if info is not q.info:raise RuntimeError("return object changed")
                tags=dict(frame=q.step_num,rgb=checksum(info["annotated_rgb"]),map=checksum(info["obstacle_map"]),
                          path=checksum(q._traj_vis._cached_path_mask) if q._traj_vis._cached_path_mask is not None else None,
                          num_path=q._traj_vis._num_drawn_points,room=checksum(q.room_coords) if q.room_coords is not None else None,
                          room_categories=checksum(q.room_categories) if q.room_categories is not None else None,
                          rng_python=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
                          rng_np=checksum(np.random.get_state()[1]),rng_torch=checksum(torch.get_rng_state()))
                output.append(dict(fixture=variant,mode=mode,iteration=iteration,seconds=elapsed,
                                   hash=hashlib.sha256(json.dumps(tags,sort_keys=True).encode()).hexdigest(),suppressed=sink.suppressed))
    summary={}
    for variant in dict.fromkeys(x["fixture"] for x in output):
        subset=[x for x in output if x["fixture"]==variant]
        summary[variant]={"identical":len({x["hash"] for x in subset})==1}
        for m in ("native","sink","compact"):
            tt=[x["seconds"] for x in subset if x["mode"]==m]
            summary[variant][m+"_median_ms"]=1000*float(np.median(tt))
    (a.out/"records.jsonl").write_text("".join(json.dumps(r)+"\n" for r in output))
    (a.out/"summary.json").write_text(json.dumps(dict(timings=summary,input_rgb=checksum(rgb),input_depth=checksum(depth),
                                              input_mask=checksum(mask),obstacle_crop=checksum(bg)),indent=2))
    if not all(x["identical"] for x in summary.values()):raise RuntimeError("state hashes differ")
    print(summary)


if __name__=="__main__":main()
