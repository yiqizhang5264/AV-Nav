"""Opt-in, target-relative RGB-D visibility. No simulator, semantic labels or NavMesh.

During a trip keep an independent, pre-motion support cloud. Its convex hull
preserves perspective projection extrema at positive depth. The hypothesized
box is still tested by the surface certificate, never used as a measured mask.
"""
import math
from functools import partial

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull, QhullError

import ch4_occlusion as oc
import ch4_sector_live as live
import ch4_axis90 as arc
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


class Controller(oc.GroundedController):
    """Normal rotating sector unless a previously planned slot is explicitly probed."""
    designated=None

    def plan_round(self):
        self.stalled=[]
        return super().plan_round()

    def motor(self,goal,face,terminal):
        # The existing short-forward test rejects a failed route. Also keep
        # its direction across replacements so a new goal cannot reuse it.
        if self.phase=='trip' and self.mode.startswith('stable') and self.last_forward is not None:
            t,previous=self.last_forward
            if t+1==self.t and math.dist(previous,self.xy)<.20:
                self.stalled.append((goal,(self.xy.copy(),self.yaw)))
                self.log('blocked_forward',origin=self.xy,yaw=self.yaw,step_m=math.dist(previous,self.xy))
        return super().motor(goal,face,terminal)

    def compute(self,repair=False,trial=False):
        if not repair and not trial:
            self.source=self.points.copy()
            self.vertices=hull(self.source)
        g=dict(self.g,surface=self.source,feature_hull=self.vertices,stall_veto=self.stalled)
        held=[]
        if repair:
            held=[v['pose'][:2] for v in self.exposures]
            held.extend(self.plan_doc.goals['ABC'.index(s)].xy for s in self.queue[1:])
        if self.designated is not None:g['station_selector']=self.select_nearby
        window=partial(arc.select_window,semantic=self.headings[self.track].yaw,
                       frozen=self.active_window if repair else None)
        return local.propose(g,self.frames,self.xy,self.uid,self.track,self.target,
                 self.round+int(trial),self.t,invalid=self.invalid if repair else (),
                 sector=window,regional=True,held=held,local_floor=True,ray_regions=True)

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
        check['legacy_updated']=live.check_shot(self.frames[-1],self.points,self.f)
        proj=tg.frame(self.g,self.xy,self.yaw,self.pitch,vertices=self.vertices)
        check['legacy_obb']=tg.frame(self.g,self.xy,self.yaw,self.pitch)
        self.log('feature_check',check=check,xy=self.xy,yaw=self.yaw,pitch=self.pitch)
        return check,proj


def install(dst):
    live.install(dst,controller_type=Controller)
