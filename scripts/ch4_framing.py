"""Opt-in framing experiment. Uses only the controller's associated RGB-D observations."""
import math
import os
from collections import deque
import numpy as np

import ch4_axis90_live as axis
import ch4_live_signal as signal
import ch4_sector_live as live
from ch4_view_route import turn
from ch4_trip_geometry import unit


def estimate(g, history, records, semantic, *, anchored=False):
    """Constrain the horizontal support rectangle with two independent semantic directions."""
    if len(records)<2 or semantic is None:
        return None,dict(reason='needs_multiple_views')
    gap=abs(turn(records[-1][1]-records[-2][1]))
    if gap>30:
        return None,dict(reason='direction_conflict',gap=gap)
    prior=np.array(g['prior']['intervals'],float)
    points=np.vstack(history)
    # Balance sampling density before fitting an envelope. Fitting samples are not
    # copied into the identity cloud if the original association rejected them.
    points=points[np.unique(np.rint(points/.03),axis=0,return_index=True)[1]]
    bottom=g['bottom_z_m']
    points=points[(points[:,2]>=bottom-.05)&(points[:,2]<=bottom+prior[2,2]+.05)]
    if len(points)<64:return None,dict(reason='sparse')
    proposals=[]
    for shift in range(-15,16,3):
        yaw=turn(semantic+shift)
        axes=np.column_stack((unit(yaw+90),unit(yaw)))
        uv=points[:,:2]@axes
        lo,hi=np.quantile(uv,[.01,.99],axis=0)
        if anchored:
            # Censored histories can add surface evidence but do not determine
            # both ends of an object. Bound expansion by the prior's uncertainty.
            a,b=np.quantile(history[-1][:,:2]@axes,[.01,.99],axis=0)
            uncertainty=(prior[:2,2]-prior[:2,1])*.5
            lo=np.maximum(lo,a-uncertainty)
            hi=np.minimum(hi,b+uncertainty)
        extent=hi-lo
        if np.any(extent>1.25*prior[:2,2]):continue
        # Penalize excess volume, heading disagreement and implausible dimensions.
        excess=np.maximum(0.,extent/prior[:2,2]-1.)
        size=np.maximum(prior[:2,1],extent)
        value=np.prod(extent)/np.prod(prior[:2,1])+.10*(shift/15.)**2+4*sum(excess**2)
        proposals.append((value,yaw,axes,lo,hi,size))
    if not proposals:return None,dict(reason='inconsistent_extent')
    _,yaw,axes,lo,hi,size=min(proposals,key=lambda r:r[0])
    observed=hi-lo
    if observed[0]<.65*prior[0,1] or observed[1]<.35*prior[1,1]:
        return None,dict(reason='incomplete',extent=observed)
    center=axes@((lo+hi)*.5)
    if math.dist(center,g['center'])>np.linalg.norm(prior[:2,2])/2:
        return None,dict(reason='association_jump')
    geom=dict(g,front_yaw_deg=yaw,front=axes[:,1],tangent=axes[:,0],center=center,
              size=[*size,g['size'][2]],anchor=center@axes[:,0],near=center@axes[:,1]+.5*size[1])
    return geom,dict(reason='refit',observed=observed,semantic=semantic,points=len(points),
                     uncertainty=gap*.5,drift=math.dist(center,g['center']))


def penalty(shot,goal,xy,face):
    if not shot:return math.inf
    # Express small image margins, centering error and deviation in action units.
    margin=max(0.,1-shot['edge']/.05)
    return (2*margin+2*(math.dist(goal,xy)/.25)**2+2*shot['center_error']+
            abs(turn(shot['yaw']-face))/30.)


def clipped(boxes,proj):
    """Only judge a box with substantial overlap with the tracked projection."""
    if not proj:return False
    l,t,r,b=proj['bbox']
    for item in boxes:
        x,y,z,w=item['box']
        inter=max(0,min(z,r)-max(x,l))*max(0,min(w,b)-max(y,t))
        union=(z-x)*(w-y)+(r-l)*(b-t)-inter
        if inter>=.25*union and (x<=1 or y<=1 or z>=639 or w>=479):
            return True
    return False


class Controller(axis.Controller):
    def __init__(self,dst):
        super().__init__(dst)
        self.mode=os.environ.get('CH4_FRAMING','baseline')
        if self.mode not in ('baseline','fit','land','both','anchored','anchored_fit','stable','stable_fit','stable_clearance','stable_route'):
            raise ValueError(self.mode)
        self.histories={}
        self.fitted=set()
        self.last_forward=None
        self.envelopes={}

    def plan_round(self):
        if self.track not in self.histories:
            self.histories[self.track]=deque([self.points.copy()],maxlen=10)
        super().plan_round()

    def request_round(self,info,delta):
        if self.mode.startswith('stable') and self.track in self.envelopes:
            # The tracker may expand its raw support every frame. Only the
            # independent-view estimator can commit a new planning envelope.
            self.g=self.envelopes[self.track]
        if info['updated'] and self.mode not in ('land','baseline'):
            # Retain the depth-connected mask before clipping to the old OBB.
            mask=signal._surface(self.frames[-1],self.boxes[info['index']])
            if mask is not None:
                raw=signal._reduced(signal._points(self.frames[-1],mask))
                self.histories[self.track].append(raw)
                self.partial=info['bbox'][0]<=1 or info['bbox'][2]>=639
        return super().request_round(info,delta)

    def observe(self,i):
        ok=super().observe(i)
        if not ok or self.mode in ('land','baseline'):return ok
        s=self.headings[self.track]
        anchored=self.mode.startswith(('anchored','stable'))
        if anchored and self.partial:
            self.log('envelope',fit=dict(reason='censored'),geometry=None)
            return ok
        g,meta=estimate(self.g,self.histories[self.track],s.records,s.yaw,anchored=anchored)
        if g is not None and self.mode.startswith('stable'):
            if self.track in self.envelopes:
                # Fuse complete horizontal boundaries only, downweight near duplicates.
                old=self.envelopes[self.track]
                w=1./(1.+len(s.records))
                angle=turn(old['front_yaw_deg']+w*turn(g['front_yaw_deg']-old['front_yaw_deg']))
                g.update(center=old['center']*(1-w)+g['center']*w,
                         size=(np.asarray(old['size'])*(1-w)+np.asarray(g['size'])*w).tolist(),
                         front_yaw_deg=angle,front=unit(angle),tangent=unit(angle+90))
                g.update(anchor=g['center']@g['tangent'],near=g['center']@g['front']+.5*g['size'][1])
            self.envelopes[self.track]=g
        self.log('envelope',fit=meta,geometry=live.compact(g) if g else None)
        if g is not None:
            self.g=g
            self.fitted.add(self.track)
        return ok

    def refined(self):
        return self.mode in ('both','land','anchored','stable','stable_clearance','stable_route') and self.phase=='trip' and (
            self.track in self.fitted or (self.mode=='land' and len(self.headings[self.track].records)>=2))

    def endpoint_cost(self,goal,face):
        if not self.refined():return None
        if self.mode in ('stable_clearance','stable_route'):
            # Room to correct a measured landing error, on top of the normal
            # body clearance already required by the 3-D occupancy layer.
            from scipy.ndimage import distance_transform_edt
            free_radius=distance_transform_edt(self.free)*live.route.CELL
            def score(xy):
                slack=float(free_radius[live.route.cell(xy)])
                risk=max(0.,1.-slack/live.local.RADIUS)
                return penalty(live.local.aim(self.g,xy),goal,xy,face)+4*risk
            return score
        return lambda xy:penalty(live.local.aim(self.g,xy),goal,xy,face)

    def travel_risk(self):
        if self.mode!='stable_route' or not self.refined():return None
        from scipy.ndimage import distance_transform_edt
        slack=distance_transform_edt(self.free)*live.route.CELL
        # The endpoint preference alone does not penalize intermediate steps.
        return 4*np.maximum(0.,1.-slack/live.local.RADIUS)

    def arrived(self,goal,terminal):
        if not super().arrived(goal,terminal):return False
        if self.refined() and self.waypoints and math.dist(self.xy,self.waypoints[-1])>.06:
            return False
        return True

    def motor(self,goal,face,terminal):
        if self.mode.startswith(('anchored','stable')) and self.last_forward is not None:
            t,p=self.last_forward
            self.last_forward=None
            if self.t==t+1 and math.dist(p,self.xy)<.20:
                self.log('short_forward',distance=math.dist(p,self.xy))
                return None
        act=super().motor(goal,face,terminal)
        if act==1:self.last_forward=(self.t,self.xy.copy())
        return act

    def check_framing(self,check,projection):
        if self.mode!='baseline':
            cut=clipped(self.boxes,projection)
            check=dict(check,detector_clipped=cut,valid=check['valid'] and not cut)
        return check


def install(dst,condition=None):
    if 'CH4_OA_GPU' not in os.environ:
        os.environ['CH4_OA_GPU']=os.environ['CUDA_VISIBLE_DEVICES']
    live.install(dst,condition,controller_type=Controller)
