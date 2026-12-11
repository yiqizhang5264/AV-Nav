"""Frontier terminal-yaw ablation for a fixed, deployed BeliefMapNav worker."""
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import json
import math
from pathlib import Path


_FRAME = ContextVar('ch4_frontier_alignment', default=None)
_INSTALLED = {}


def delta_deg(target, actual):
    return (target-actual+180.)%360.-180.


def xy(value):
    if value is None or len(value)!=2:return None
    pair=tuple(map(float,value)); return pair if all(map(math.isfinite,pair)) else None


@dataclass
class Visit:
    center: tuple
    floor: int
    bearing: float
    last_step: int
    last_heading: float
    spent: int = 0
    ended: str = ''


@dataclass
class Capture:
    policy: object
    step: int
    floor: int
    frontiers: tuple = ()
    extrinsics: object = None
    gains: object = None
    station: object = None
    entry: object = None
    nav_station: object = None
    raw_action: object = None
    scoring: bool = False
    calls: int = 0


def audit_gain(c):
    """Bind the actual winner to its own native four frusta, scores and cameras."""
    if c.station is None or c.entry is None or c.nav_station!=c.station or c.calls!=1:
        return None,'unbound_station'
    if c.frontiers.count(c.station)!=1 or c.gains is None or c.extrinsics is None:
        return None,'unbound_frusta'
    if len(c.gains)!=4*len(c.frontiers) or len(c.extrinsics)!=len(c.gains):return None,'unbound_frusta'
    best=float(c.entry[0]);yaw=math.degrees(float(c.entry[3]))%360
    first=4*c.frontiers.index(c.station);angles=[];values=[]
    for i in range(first,first+4):
        matrix=c.extrinsics[i]
        center=tuple(-sum(float(matrix[k][d])*float(matrix[k][3]) for k in range(3)) for d in (0,1))
        if math.dist(center,c.station)>1.e-4:return None,'frustum_station_mismatch'
        angles.append(math.degrees(math.atan2(float(matrix[2][1]),float(matrix[2][0])))%360.)
        values.append(float(c.gains[i]))
    if not all(map(math.isfinite,angles+values+[best,yaw])):return None,'nonfinite_gain'
    if any(abs(delta_deg(x,y))>1.e-3 for x,y in zip(angles,(0.,90.,270.,180.))):return None,'unexpected_camera_axes'
    if best<=0. or not math.isclose(best,max(values),rel_tol=1.e-6,abs_tol=1.e-8):return None,'uninformative_gain'
    winners=[i for i,v in enumerate(values) if math.isclose(v,best,rel_tol=1.e-6,abs_tol=1.e-8)]
    if len(winners)!=1:return None,'gain_tie'
    if abs(delta_deg(angles[winners[0]],yaw))>1.e-3:return None,'winner_bearing_mismatch'
    return dict(yaw=yaw,scores=values,angles=angles),'ok'


def command(visit, *, step, floor, station, pose, heading, yaw, turn, budget, radius):
    dist=math.dist(pose,station);error=delta_deg(yaw,heading); tol=turn/2+1.e-4
    if dist>radius:return None,None,'outside_station'
    if visit is None or visit.floor!=floor or visit.last_step!=step-1 or math.dist(visit.center,station)>.35:
        visit=Visit(station,floor,yaw,step,heading)
    else:
        if visit.spent and abs(delta_deg(visit.bearing,yaw))>1.e-3:
            visit.ended='winner_changed_in_visit'
        if visit.spent and not visit.ended and abs(error)>tol and abs(delta_deg(visit.bearing,visit.last_heading))-abs(error)<turn/2:
            visit.ended='no_observed_turn_progress'
        visit.last_step=step;visit.last_heading=heading
    if visit.ended:return visit,None,visit.ended
    if abs(error)<=tol:visit.ended='aligned';return visit,None,'aligned'
    shortest=math.ceil((abs(error)-tol)/turn)
    if shortest>=budget-step:return visit,None,'insufficient_observation_budget'
    if visit.spent>=math.ceil(180./turn):visit.ended='half_turn_cap';return visit,None,visit.ended
    visit.spent+=1
    return visit,2 if error>0 else 3,'correct_yaw'


def attach(policy_type,base_type,slam_type,arm,trace_path,step_budget=500,turn_degrees=30.,radius_m=.5):
    """Install once before evaluation; each process and run writes a new trace file."""
    trace=Path(trace_path)
    if arm not in ('shadow','align') or step_budget<1 or not(0<turn_degrees<=90 and radius_m>0):
        raise ValueError('Invalid frontier-alignment experiment configuration')
    key=(policy_type,base_type,slam_type)
    signature=(arm,str(trace.resolve()),step_budget,turn_degrees,radius_m)
    if key in _INSTALLED:
        if _INSTALLED[key]!=signature:raise RuntimeError('A different frontier alignment experiment is installed')
        return trace
    for cls,name in ((policy_type,'_explore'),(policy_type,'_get_max_information_gain'),(base_type,'_pointnav'),(slam_type,'get_information_gain')):
        if not callable(getattr(cls,name,None)):raise ValueError('Missing deployed interface '+name)
    trace.parent.mkdir(parents=True,exist_ok=True)
    with trace.open('x',encoding='utf8') as out:
        out.write(json.dumps(dict(event='install',arm=arm,step_budget=step_budget,turn_degrees=turn_degrees,radius_m=radius_m))+'\n')

    def tick_log(row):
        with trace.open('a',encoding='utf8') as out:out.write(json.dumps(row,allow_nan=False)+'\n')

    old_gain=slam_type.get_information_gain
    @wraps(old_gain)
    def gain(s,attributes,probabilities,extrinsics,observation_range):
        result=old_gain(s,attributes,probabilities,extrinsics,observation_range);c=_FRAME.get()
        if c is not None and c.scoring and s is c.policy.slam:
            c.calls+=1;c.extrinsics=extrinsics;c.gains=result[0]
        return result

    old_rank=policy_type._get_max_information_gain
    @wraps(old_rank)
    def rank(p,obs,frontiers):
        c=_FRAME.get()
        if c is None or p is not c.policy:return old_rank(p,obs,frontiers)
        c.frontiers=tuple(xy(q) for q in frontiers);c.scoring=True
        try:result=old_rank(p,obs,frontiers)
        finally:c.scoring=False
        selected,_,gain_dict=result; c.station=xy(selected);c.entry=gain_dict.get(tuple(selected))
        return result

    old_pointnav=base_type._pointnav
    @wraps(old_pointnav)
    def pointnav(p,goal,stop=False):
        result=old_pointnav(p,goal,stop=stop);c=_FRAME.get()
        if c is not None and p is c.policy and not stop:
            c.nav_station=xy(goal);c.raw_action=int(result.item())
        return result

    old_explore=policy_type._explore
    @wraps(old_explore)
    def explore(p,obs):
        c=Capture(p,int(p._num_steps),int(p._cur_floor_index));token=_FRAME.set(c)
        try:native=old_explore(p,obs)
        finally:_FRAME.reset(token)
        selected=c.station; visit=getattr(p,'_ch4_frontier_visit',None); proposed=None;info=None
        original=int(native.item());pose=xy(p._observations_cache['robot_xy']);heading=math.degrees(float(p._observations_cache['robot_heading']))
        if c.step!=int(p._num_steps) or c.floor!=int(p._cur_floor_index) or p.mode!='explore' or p._pitch_angle or not p._climb_stair_over or not p._done_initializing:
            reason='native_priority';visit=None
        elif selected is None or c.nav_station!=selected or xy(p._last_goal)!=selected:
            reason='no_fresh_selected_station';visit=None
        elif pose is None or not math.isfinite(heading):reason='invalid_pose';visit=None
        elif c.raw_action not in (1,2,3) or c.raw_action!=original:
            reason='native_stop_or_fallback';visit=None
        elif math.dist(pose,selected)>radius_m:
            reason='outside_station';visit=None
        else:
            info,reason=audit_gain(c)
            if info is not None:
                visit,proposed,reason=command(visit,step=c.step,floor=c.floor,station=selected,pose=pose,heading=heading,yaw=info['yaw'],turn=turn_degrees,budget=step_budget,radius=radius_m)
            else:visit=None
        p._ch4_frontier_visit=visit
        action=original;result=native
        if proposed is not None and proposed!=original and arm=='align':
            # The native RNN consumed the true current observation. Its next update must
            # receive the movement actually executed in this observation interval.
            result=native.new_full(native.shape,proposed);p._pointnav_policy.pointnav_prev_actions.fill_(proposed);action=proposed
        tick_log(dict(event='frontier',arm=arm,t=c.step,floor=c.floor,station=selected,pose=pose,heading=heading if math.isfinite(heading) else None,raw=c.raw_action,native=original,proposed=proposed,executed=action,reason=reason,scored=info))
        return result

    slam_type.get_information_gain=gain;policy_type._get_max_information_gain=rank
    base_type._pointnav=pointnav;policy_type._explore=explore;_INSTALLED[key]=signature
    return trace


def install(arm,trace_path,step_budget=500,turn_degrees=30.,radius_m=.5):
    from vlfm.mapping.openfusion.slam import VLSLAM
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
    from vlfm.policy.itm_policy import BaseITMPolicy
    return attach(BaseITMPolicy,BaseObjectNavPolicy,VLSLAM,arm,trace_path,step_budget,turn_degrees,radius_m)
