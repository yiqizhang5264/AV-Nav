"""Record numeric native route solver inputs/outputs and the subsequent retained target."""
from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path

import numpy as np


def attach(policy,planner,out):
    current=ContextVar("chapter4_route_call",default=None)
    file=Path(out)
    with file.open("x") as stream:
        stream.write(json.dumps(dict(event="install",adapter="post-return copies; no solver/RNG call added"))+"\n")
    gain=policy._get_max_information_gain
    solver=planner.infer
    @wraps(solver)
    def infer(obj,waypoints,probs,*a,**kw):
        result=solver(obj,waypoints,probs,*a,**kw)
        active=current.get()
        if active is not None:
            points=np.asarray(waypoints)
            native=np.asarray(result["sorted_pts"])
            if (points.ndim!=2 or points.shape[1]!=2 or len(native)!=len(points)
                    or not np.array_equal(native[0],points[0])):
                raise ValueError("Unexpected deployment solver interface")
            active["solver"].append(dict(points=points.tolist(),values=np.asarray(probs).tolist(),
                coordinate_dtype=str(points.dtype),value_dtype=str(np.asarray(probs).dtype),
                returned=native.tolist(),returned_values=np.asarray(result["sorted_values"]).tolist()))
        return result
    @wraps(gain)
    def rank(p,obs,frontiers):
        row=dict(event="route",t=int(p._num_steps),floor=str(p._cur_floor_index),
                 previous=np.asarray(p._last_frontier).tolist(),previous_goal=np.asarray(p._last_goal).tolist(),
                 kept_before=int(p._last_point_num),stuck_before=int(p.stuck_count),solver=[])
        token=current.set(row)
        try:
            result=gain(p,obs,frontiers)
            row["chosen"]=np.asarray(result[0]).tolist()
            row["chosen_gain"]=float(result[1])
        finally:
            current.reset(token)
        if len(row["solver"])!=1:
            raise ValueError("Expected one native path order per valid frontier scoring call")
        with file.open("a") as stream:stream.write(json.dumps(row,allow_nan=False)+"\n")
        return result
    policy._get_max_information_gain=rank
    planner.infer=infer


def install(out):
    from vlfm.planner.SA_inte import SA
    from vlfm.policy.itm_policy import BaseITMPolicy
    attach(BaseITMPolicy,SA,out)
