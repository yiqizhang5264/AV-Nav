"""A one-opportunity natural transfer test of the frozen camera decision and linked evidence model."""
from dataclasses import dataclass,field
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import camera_geometry as camera
from . import instance_decision_value as model_api
from . import live_adapter
from .source_pair import digest


ARMS=("linked_shadow","linked_memory","linked_forward","linked_active")
MODEL_SHA="c1db6bf7e7c4efaa4488424aae7d4d9615e9cdbc2826a5291a9fc2b2c1f7e351"


def top_observation(c):
    options=[]
    for box,origins in c.box_sources.items():
        for event in origins:
            if event["model"]=="YOLOv7":
                options.append((event["score"],box,event["raw_xyxy_normalized"]))
    if not options:return None
    score,box,raw=max(options,key=lambda x:x[0])
    verdict=c.reviews.get(box)
    if score<.8:signal="weak"
    elif verdict is None:return None
    else:signal={"accept":"yes","reject":"no"}.get(verdict.value,"invalid")
    return score,signal,raw


def cloud(c,metric,mask):
    h,w=metric.shape
    v,u=np.nonzero(mask & np.isfinite(metric))
    if len(u)<24:return None
    ix=np.linspace(0,len(u)-1,min(2048,len(u)),dtype=int)
    z=metric[v[ix],u[ix]]
    local=np.column_stack((z,-(u[ix]-w/2)*z/c.fx,(h/2-v[ix])*z/c.fy))
    return local@c.transform[:3,:3].T+c.transform[:3,3]


def bilateral(source,observed):
    if source is None or observed is None:return (0.,0.)
    return (float(np.mean(cKDTree(observed).query(source)[0]<=.10)),
            float(np.mean(cKDTree(source).query(observed)[0]<=.10)))


def pose_close(expected,observed):
    return (math.dist((expected.x,expected.y),(observed.x,observed.y))<=.08
            and abs(live_adapter._wrap(expected.yaw-observed.yaw))<=5)


def safe(p,pose,commands):
    current=pose
    for cmd in commands:
        new=current.move(cmd,.25,30.)
        if cmd==1 and not live_adapter._clear_segment(p._obstacle_map,current,new):
            return False
        current=new
    return True


def toward(p,pose,points):
    if points is None:return []
    xy=np.median(points[:,:2],axis=0)
    dx,dy=xy-np.array([pose.x,pose.y])
    theta=live_adapter._wrap(math.degrees(math.atan2(dy,dx))-pose.yaw)
    turns=round(theta/30.)
    if abs(turns)>1:return []
    seq=([2 if turns>0 else 3]*abs(turns))+[1]
    return seq if math.hypot(dx,dy)>.5 and safe(p,pose,seq) else []


@dataclass
class State:
    source_t:int=-1
    floor:object=None
    source_signal:object=None
    source_cloud:object=None
    source_rgb:object=None
    start_pose:object=None
    possible_poses:dict=field(default_factory=dict)
    queue:list=field(default_factory=list)
    expected:object=None
    last_t:int=-1
    expiry:int=-1
    consumed:bool=False
    after_evidence:bool=False
    observed_rgb:set=field(default_factory=set)


def install(arm,out,cap):
    if arm not in ARMS:raise ValueError(arm)
    import vlfm.policy.itm_policy as deployed
    modelpath=Path(os.environ["CH4_LINKED_MODEL"])
    if digest(modelpath)!=MODEL_SHA:raise ValueError("Different linked-view fit")
    fitted=json.loads(modelpath.read_text())
    if fitted["algorithm_sha"]["instance_decision_value.py"]!=digest(Path(model_api.__file__)):
        raise ValueError("Inference differs from the frozen fit algorithm")
    fitted=fitted["model"]
    out=Path(out)
    trace=out/"ch4_linked.jsonl"
    with trace.open("x") as f:
        f.write(json.dumps(dict(event="install",arm=arm,model=MODEL_SHA,cap=cap,
                    support="first ordinary exploration opportunity with a YOLO return and known source signal",
                    unresolved_followup_steps=6,scope="one linked instance, original STOP and target takeover"))+"\n")
    def emit(event,t,**fields):
        with trace.open("a") as f:f.write(json.dumps(dict(event=event,t=t,**fields),allow_nan=False)+"\n")
    def captured(c,rgb):
        p=c.policy
        p._ch4_linked_frame=(int(p._num_steps),c,rgb)
    live_adapter.install("baseline",out,cap,on_capture=captured)
    native=deployed.BaseITMPolicy._explore
    state=State()

    def get_view(p,c,rgb,box):
        h,w=rgb.shape[:2]
        bounds=np.asarray(box)*np.array([w,h,w,h])
        # Request the clean single-box contour for both treatment and shadow arms.
        mask=np.asarray(p._mobile_sam.segment_bbox(rgb,bounds.tolist())).astype(bool)
        d=np.asarray(c.depth).reshape(h,w)
        # The deployed policy's RGB-D is normalized and clipped. Exclude readings at
        # the clipping limits instead of assigning an invented surface to those rays.
        metric=np.where((d>0)&(d<1)&np.isfinite(d),c.near+(c.far-c.near)*d,np.nan)
        return metric,mask,cloud(c,metric,mask)

    @wraps(native)
    def explore(p,obs):
        result=native(p,obs)
        t=int(p._num_steps)
        original=int(result.item())
        if state.consumed:return result
        if (not p._done_initializing or not p._climb_stair_over or p._pitch_angle
                or p.mode!="explore" or original not in (1,2,3)):
            return result
        frame=getattr(p,"_ch4_linked_frame",None)
        if not frame or frame[0]!=t:return result
        _,c,rgb=frame
        pose=live_adapter._pose(p)
        if state.source_t>=0 and (state.floor!=p._cur_floor_index or t!=state.last_t+1
                                or (state.expected is not None and not pose_close(state.expected,pose))):
            emit("end",t,reason="interrupted_or_unreached")
            state.consumed=True
            return result
        state.last_t=t
        state.expected=None
        if state.source_t>=0 and t>state.expiry:
            emit("end",t,reason="window_elapsed")
            state.consumed=True
            return result
        if state.source_t>=0 and not state.queue and state.after_evidence:
            emit("end",t,reason="linked_decision_completed")
            state.consumed=True
            return result
        identified=top_observation(c)
        if state.source_t<0:
            if identified is None:return result
            score,sig,box=identified
            if rgb.shape[:2]!=(480,640) or not math.isclose(c.fx,320/math.tan(math.radians(79/2)),rel_tol=.01):
                raise ValueError("Unregistered observation intrinsics")
            metric,mask,surface=get_view(p,c,rgb,box)
            plans=camera.view_plans(metric,mask,True)
            projections=camera.projected_scores(metric,mask,plans)
            costs={k:len(v) for k,v in plans.items()}
            pred=model_api.decide(fitted,sig,costs,projections)
            requested=pred["selected"] if arm=="linked_active" else "forward" if arm=="linked_forward" else "stay"
            seq=plans[requested]
            feasible=safe(p,pose,seq) and t+len(seq)<cap
            state.source_t,state.source_signal,state.source_cloud=t,sig,surface
            state.start_pose=pose
            state.possible_poses=plans
            state.floor=p._cur_floor_index
            state.source_rgb=hashlib.sha256(rgb.tobytes()).hexdigest()
            state.observed_rgb.add(state.source_rgb)
            state.queue=list(seq) if feasible else []
            state.expiry=min(cap-1,t+len(state.queue)+6)
            emit("source",t,signal=sig,score=score,box=list(box),rgb=state.source_rgb,mask_pixels=int(mask.sum()),
                 cloud_points=0 if surface is None else len(surface),decision=pred,requested=requested,
                 attainable_on_current_map=feasible,planned=list(state.queue))
            # With adequate initial evidence and no further camera requested,
            # a bounded reversible approach uses only the observed surface.
            if not state.queue and pred["prior"]>=.5 and arm!="linked_shadow":
                state.queue=toward(p,pose,surface)
                state.after_evidence=True
        elif not state.queue and identified is not None:
            score,sig,box=identified
            rgb_id=hashlib.sha256(rgb.tobytes()).hexdigest()
            if rgb_id not in state.observed_rgb:
                state.observed_rgb.add(rgb_id)
                _,_,surface=get_view(p,c,rgb,box)
                ab,ba=bilateral(state.source_cloud,surface)
                linked=min(ab,ba)>=.10 and max(ab,ba)>=.30 and 1-ba>=.10 and sig in ("weak","yes","no")
                # Attribute the measured view only to a registered pose with matching
                # location and sensor orientation. Off-lattice views remain unknown.
                dx,dy=pose.x-state.start_pose.x,pose.y-state.start_pose.y
                theta=math.radians(state.start_pose.yaw)
                along=dx*math.cos(theta)+dy*math.sin(theta)
                left=-dx*math.sin(theta)+dy*math.cos(theta)
                actual=relative_camera(along,left,live_adapter._wrap(pose.yaw-state.start_pose.yaw),state.possible_poses)
                if actual in (None,"stay"):linked=False
                probability=model_api.update(fitted,state.source_signal,actual or "stay",dict(informative=linked,signal=sig))
                emit("next_evidence",t,signal=sig,score=score,source_supported=ab,endpoint_supported=ba,
                     informative=bool(linked),actual_camera=actual,posterior=probability,rgb=rgb_id)
                if linked:
                    state.after_evidence=True
                    if probability>=.5 and arm!="linked_shadow":state.queue=toward(p,pose,surface)
        if not state.queue:return result
        cmd=state.queue[0]
        if not safe(p,pose,[cmd]) or t>=cap-1:
            emit("end",t,reason="new_obstacle_or_budget")
            state.consumed=True
            return result
        state.queue.pop(0)
        state.expected=pose.move(cmd,.25,30.)
        emit("action",t,native=original,executed=cmd,after_evidence=state.after_evidence)
        if cmd==original:return result
        p._pointnav_policy.pointnav_prev_actions.fill_(cmd)
        return result.new_full(result.shape,cmd)
    deployed.BaseITMPolicy._explore=explore


def relative_camera(along,left,yaw,plans):
    match=[]
    for name,commands in plans.items():
        right_yaw,right,forward=camera.plan_pose(commands)
        distance=math.hypot(along-forward,left+right)
        angle=abs(live_adapter._wrap(yaw+math.degrees(right_yaw)))
        if distance<.125 and angle<15.:
            match.append((distance,angle,len(commands),name))
    return min(match)[-1] if match else None
