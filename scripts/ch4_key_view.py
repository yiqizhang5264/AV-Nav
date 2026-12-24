"""Opt-in, target-relative RGB-D visibility. No simulator, semantic labels or NavMesh.

During a trip keep an independent, pre-motion support cloud. Its convex hull
preserves perspective projection extrema at positive depth. The hypothesized
box is still tested by the surface certificate, never used as a measured mask.
"""
import dataclasses
import math
from functools import partial

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull, QhullError

import ch4_occlusion as oc
import ch4_sector_live as live
import ch4_axis90 as arc
from ch4_framing import clipped
from ch4_sector_live import local, route, review, tg


def key_check(frame, points, f):
    """Geometric proxy for feature visibility; only the semantic review identifies parts."""
    points=np.asarray(points)
    if not len(points) or not np.isfinite(points).all():
        return dict(valid=False,reason='no_support')
    legacy=live.check_shot(frame,points,f)
    inside,supported=live.visible(frame,points,f)
    # Screen lateral separation, world vertical separation. Split by support
    # medians to avoid donating all weight to the largest patch.
    rel=(points-frame[0])@frame[1]
    u=rel[:,0]/np.maximum(.01,rel[:,2])
    left=u<=np.median(u)
    right=u>=np.median(u)
    horizontal=[float(supported[b].mean()) for b in (left,right)]
    ok=inside.all() and legacy['supported']>=.25 and min(legacy['bands']+horizontal)>=.20
    return dict(legacy,valid=bool(ok),legacy=legacy,horizontal=horizontal,n=len(points))


def hull(points):
    p=np.asarray(points)
    if len(p)<4:return p
    try:return p[ConvexHull(p).vertices]
    except QhullError:return p


def dock_projection(clouds,pose,yaw,pitch,f,offset):
    """Upper bounds on depth support from geometry only. Never authorize STOP."""
    camera=dict(height=pose[2],focal=f)
    def estimate(angle,action):
        counts={}
        for name,cloud in clouds.items():
            u,v,z=tg.project(cloud,camera,pose[:2],yaw,angle)
            inside=(u>=0)&(u<640)&(v>=0)&(v<480)&(z>=.5)&(z<5.)
            n,total=int(inside.sum()),len(cloud)
            counts[name]=dict(inside=n,total=total,fraction=n/total,
                              possible=live.enough_dock_points(n,total))
        return dict(pitch=angle,action=action,**counts,
                    possible=all(r['possible'] for r in counts.values()),
                    score=min(r['fraction'] for r in counts.values()))

    trials=[estimate(pitch,None)]
    if not trials[0]['possible'] and offset>0:
        for angle,action in ((pitch-offset,5),(pitch+offset,4)):
            if abs(angle)<=60:
                trials.append(estimate(angle,action))
    # Require a feasible projection in BOTH clouds. Avoid leveling/looking loops.
    best=max((x for x in trials[1:] if x['possible']),key=lambda x:x['score'],default=None)
    return trials,best


class Controller(oc.GroundedController):
    """Normal rotating sector unless a previously planned slot is explicitly probed."""
    designated=None

    def begin_dock(self):
        self.dock_looks=set()
        return super().begin_dock()

    def dock_pitch(self,delta,clearance):
        # The parent already checked authorization, the body and horizontal bearing.
        remaining=self.available-(self.t-self.begin)
        cell=route.cell(self.xy)
        if remaining<2 or cell in self.dock_looks:return
        clouds=dict(legacy=self.points,shared=self.shared)
        for cloud in clouds.values():
            if not len(cloud) or not np.isfinite(cloud).all():return
            if not .35<=np.linalg.norm(cloud[:,:2]-self.xy,axis=1).min()<=.85:return
        trials,best=dock_projection(clouds,self.frames[-1][0],self.yaw,self.pitch,
                                    self.f,float(self.policy._pitch_angle_offset))
        self.log('dock_projection',xy=self.xy,yaw=self.yaw,pitch=self.pitch,remaining=remaining,
                 yaw_error_deg=delta,approved_offset=clearance,candidates=trials,
                 action=best['action'] if best else None)
        if best is not None:
            self.dock_looks.add(cell)
            return best['action']

    def plan_round(self):
        self.stalled=[]
        self.here_checked=None
        self.last_forward=None
        return super().plan_round()

    def _here_ok(self,slot):
        """Rebuild the standing certificate at the actual pose. Never snap the robot."""
        if any(math.dist(self.xy,v['pose'][:2])<.25-1.e-9 for v in self.exposures):
            return False,'duplicate_exposure'
        if any(math.dist(self.xy,self.plan_doc.goals['ABC'.index(s)].xy)<.25-1.e-9
               for s in self.queue[1:]):
            return False,'reserved_for_other_station'
        if math.dist(self.xy,self.plan_doc.goals['ABC'.index(slot)].xy)>.50+1.e-8:
            # Outside the local two-step neighbourhood, compete normally
            # with the other replacements rather than taking over the slot.
            return False,'outside_station_neighbourhood'
        origin,center=self.landing_windows[slot]
        if center is not None and abs(route.turn(live.heading(*(self.xy-origin))-center))>45.+1.e-8:
            return False,'outside_sector'
        if not .5<math.dist(self.xy,self.g['center'])<=local.LIMIT:
            return False,'outside_range'
        shot=self.aim_at(self.xy)
        if not shot or any(math.dist(self.xy,p)<.05 and abs(route.turn(shot['yaw']-y))<1
                           and abs(shot['pitch']-tilt)<1 for p,y,tilt in self.failed_poses):
            return False,'no_new_framing'
        vol=local._Volume(self.g,self.xy,local_floor=self.local_floor)
        keys,trail=local._keys(self.frames,np.asarray(self.g['center']),self.g['height'])
        for i in keys:vol.integrate(*self.frames[i])
        proof={}
        grid,approved=self.stand_grid(vol,trail,proof)
        if not len(approved) or np.linalg.norm(approved-self.xy,axis=1).min()>1.e-6:
            return False,'body_or_sight'
        # Require both bands of the pre-motion target to have known, clear rays.
        g=dict(self.g,surface=self.source,feature_hull=self.vertices)
        support,proxy=vol.support(g)
        if proxy or not support or vol.visibility(g,self.xy[None],np.array([shot['yaw']]),
                 np.array([shot['pitch']]),support)[0]!=0:
            return False,'support_rays'
        self.free=grid
        self.landing_cells[slot]=self.landing_cells[slot] | {route.cell(self.xy)}
        return True,'certified'

    def stand_grid(self,vol,trail,proof):
        grid,approved=super().stand_grid(vol,trail,proof)
        if self.stalled:
            oc.veto_stalls(grid,self.stalled,self.xy)
            approved=approved[np.asarray([grid[route.cell(p)] for p in approved],dtype=bool)]
        return grid,approved

    def check_framing(self,check,projection):
        result=super().check_framing(check,projection)
        if self.review_guard:
            result=dict(result,geometry_before_binding=bool(result['valid'] and projection))
        if result['valid'] and self.t not in self.captures:
            return dict(result,valid=False,reason='no_unique_live_mask')
        return result

    def arrived(self,goal,terminal):
        if self.phase!='trip' or self.designated is not None:
            return super().arrived(goal,terminal)
        distance=math.dist(self.xy,goal)
        if distance>=.25:return False
        # A legal stance within one step wins over the old lattice endpoint.
        # Refresh stale grid membership, without relaxing visibility or body checks.
        slot=self.queue[0]
        key=(self.plan_doc.key,slot,tuple(self.xy))
        if self.here_checked!=key:
            ok,why=self._here_ok(slot)
            self.log('near_station',station=slot,actual=self.xy,goal=goal,offset=distance,
                     passed=ok,reason=why)
            if not ok:return False
            self.here_checked=key
        if not terminal(self.xy):return False
        self.waypoints=[]
        self.last_forward=None
        return True

    def failure(self,reason):
        if (self.designated is None and self.phase=='trip' and reason=='route_or_safety'
                and self.attempt<=self.max_station_replacements):
            slot=self.queue[0]
            i='ABC'.index(slot)
            goals=list(self.plan_doc.goals)
            old=goals[i]
            ok,why=self._here_ok(slot)
            self.log('station_recheck',station=slot,actual=self.xy,goal=old.xy,
                     offset=math.dist(self.xy,old.xy),passed=ok,reason=why)
            if ok:
                # Keep K and all other slots. A replacement still consumes one
                # retry, and the same final live exposure gates apply.
                shot=self.aim_at(self.xy)
                vec=self.xy-self.g['center']
                theta=old.theta+route.turn(live.heading(*vec)-self.g['front_yaw_deg']-old.theta)
                goals[i]=review.Station(tuple(map(float,self.xy)),theta,float(np.linalg.norm(vec)),
                                        float(shot['edge']),True)
                self.invalid.append(old.xy)
                self.attempt+=1
                self.plan_doc=dataclasses.replace(self.plan_doc,goals=tuple(goals))
                for v in self.exposures:v['plan_key']=self.plan_doc.key
                self.here_checked=(self.plan_doc.key,slot,tuple(self.xy))
                self.saved_shots[slot]=shot
                self.measured_candidate=(self.t,None)
                self.waypoints,self.visited,self.last_forward=[],{},None
                self.log('use_actual_stance',station=slot,attempt=self.attempt,shot=shot,
                         plan=self.plan_doc,actual=self.xy)
                return self.advance()
        return super().failure(reason)

    def motor(self,goal,face,terminal):
        # The existing short-forward test rejects a failed route. Also keep
        # its direction across replacements so a new goal cannot reuse it.
        if self.phase=='trip' and self.mode.startswith('stable') and self.last_forward is not None:
            t,previous=self.last_forward
            if t+1==self.t and math.dist(previous,self.xy)<.20:
                self.stalled.append((goal,(self.xy.copy(),self.yaw)))
                self.log('blocked_forward',origin=self.xy,yaw=self.yaw,step_m=math.dist(previous,self.xy))
        return super().motor(goal,face,terminal)

    def proposal(self,repair):
        # An adopted orientation trial is cached by the parent. Only an
        # accepted new round commits the latest pre-motion support snapshot.
        if not repair:
            self.source=self.points.copy()
            self.vertices=hull(self.source)
        return super().proposal(repair)

    def compute(self,repair=False,trial=False):
        source,vertices=(self.points,hull(self.points)) if trial else (self.source,self.vertices)
        g=dict(self.g,surface=source,feature_hull=vertices,stall_veto=self.stalled)
        measured=None
        if self.designated is None and self.consider_measured and self.t>self.begin:
            shot=tg.frame(g,self.xy,self.yaw,self.pitch,vertices=vertices)
            z=tg.project(tg.corners(g),g,self.xy,self.yaw,self.pitch)[2]
            if z.min()<.5 or z.max()>5.:shot=None
            check=key_check(self.frames[-1],source,self.f)
            cut=clipped(self.boxes,shot)
            measured=dict(shot=shot,check=check,clipped=cut,usable=bool(shot and check['valid'] and not cut))
        held=[]
        if repair:
            held=[v['pose'][:2] for v in self.exposures]
            held.extend(self.plan_doc.goals['ABC'.index(s)].xy for s in self.queue[1:])
        if self.designated is not None:g['station_selector']=self.select_nearby
        window=partial(arc.select_window,semantic=self.headings[self.track].yaw,
                       frozen=self.active_window if repair else None)
        return local.propose(g,self.frames,self.xy,self.uid,self.track,self.target,
                 self.round+int(trial),self.t,invalid=self.invalid if repair else (),
                 sector=window,regional=True,held=held,local_floor=True,ray_regions=True,
                 measured=measured)

    def select_nearby(self,g,grid,info,xy,angles,edge,uid,track_id,target,round_id,t0):
        """Conditional one-slot experiment. Do not silently select a different sector."""
        slot,original=self.designated
        r=np.linalg.norm(xy-g['center'],axis=1)
        vec=np.array(original.xy)-g['center']
        a=route.turn(live.heading(*vec)-g['front_yaw_deg'])
        radius=float(np.linalg.norm(vec))
        offset=np.linalg.norm(xy-original.xy,axis=1)
        near=offset<=.5+1.e-8  # within two forward actions of the designated station
        info.update(n_near=int(near.sum()),nominal=original.xy)
        if not near.any():
            info['reason']='no_nearby_replacement'
            return None,grid,info
        slack=distance_transform_edt(grid)*route.CELL
        cells=[route.cell(p) for p in xy]
        margin=np.array([slack[c] for c in cells])
        deviation=np.hypot(r-radius,radius*np.radians((angles-a+180)%360-180))
        # Clearance is a preference between safe cells, never a collision override.
        loss=deviation+np.maximum(0,local.RADIUS-margin)
        # After a shortened translation prefer a new plan at the measured
        # position, but only when that position survived ALL candidate checks.
        here=np.flatnonzero(near & (np.linalg.norm(xy-self.xy,axis=1)<1.e-7))
        if self.stalled and len(here):
            i=int(here[0])
            info['measured_after_stall']=True
        else:
            i=min(np.flatnonzero(near),key=lambda j:(loss[j],-edge[j],cells[j]))
        q=review.Station(tuple(map(float,xy[i])),float(angles[i]),float(r[i]),float(edge[i]),True)
        plan=review.Plan(uid,track_id,target,round_id,t0,(float(a),)*3,(q,)*3,('ABC',),(slot,))
        info.update(landing_cells=[list(map(int,c)) for c,v in zip(cells,near) if v],
                    reason='designated_station',sector90=dict(mode='narrow',center=None),
                    shots={slot:local.aim(g,q.xy)},deviation_m=float(deviation[i]),
                    slack_m=float(margin[i]),nominal_offset_m=float(offset[i]))
        return plan,grid,info

    def refined(self):
        return self.phase=='trip' and self.mode=='stable_route' or super().refined()

    def aim_at(self,xy):
        return local.aim(dict(self.g,feature_hull=self.vertices),xy)

    def exposure_check(self):
        check=key_check(self.frames[-1],self.source,self.f)
        z=tg.project(tg.corners(self.g),self.g,self.xy,self.yaw,self.pitch)[2]
        if z.min()<.5 or z.max()>5. or not live.visible(self.frames[-1],self.points,self.f)[0].all():
            check=dict(check,valid=False,reason='surface_outside_camera')
        check['legacy_updated']=live.check_shot(self.frames[-1],self.points,self.f)
        proj=tg.frame(self.g,self.xy,self.yaw,self.pitch,vertices=self.vertices)
        check['legacy_obb']=tg.frame(self.g,self.xy,self.yaw,self.pitch)
        self.log('feature_check',check=check,xy=self.xy,yaw=self.yaw,pitch=self.pitch)
        return check,proj


def install(dst):
    oc.reconcile.install(dst,use_latest=True,controller_type=Controller)
