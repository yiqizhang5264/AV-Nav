"""Interior occlusion as an alternative source of live review proposals.

No annotations, stored actions, floor plans, scene names, or endpoint feedback.
The pre-view waypoint only improves the map. It cannot supply a final photo.
"""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
import ch4_sector_live as live
import ch4_live_signal as signal
import ch4_evidence as evidence
import ch4_reconcile as reconcile


def boundary(mask, depth, focal):
    """Look for coherent foreground/background junctions on measured side contours.

    Return signed geometry in the *trigger camera*, with positive travel to
    camera right when the near side is on the left. Zero and clipped depth
    never vote. One step of parallax is a screening estimate, not an action.
    """
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    lines, first, count = np.unique(rows, return_index=True, return_counts=True)
    candidates = []
    for direction in (1,-1):
        x = cols[first if direction==1 else first+count-1]
        offsets = x[:,None] - direction*np.arange(1,6)
        valid = (offsets>=0)&(offsets<depth.shape[1])
        strip = depth[lines[:,None], offsets.clip(0,depth.shape[1]-1)]
        far = depth[lines,x]
        gap = np.maximum(.20, .05*far)
        near = valid & (strip>.5)&(strip<5.)&(strip<far[:,None]-gap[:,None])
        ok = (near.sum(1)>=3)&(far>.5)&(far<5.)&(count>=3)
        ids = np.flatnonzero(ok)
        if not len(ids):
            continue
        splits = (np.diff(lines[ids])>1)|(np.abs(np.diff(x[ids]))>2)
        run = max(np.split(ids,np.where(splits)[0]+1),key=len)
        if len(run)<max(6,math.ceil(len(lines)/3)):
            continue
        zn = float(np.median(strip[run][near[run]]))
        zf = float(np.median(far[run]))
        disp = focal*.25*(1/zn-1/zf)
        # Require a resolvable displacement, including relative to the visible width.
        width = int(cols.max()-cols.min()+1)
        if disp<max(2.,width*.05):
            continue
        # A foreground strip extending above or below the visible silhouette
        # helps distinguish an independent occluder from within-object relief.
        xm = int(round(np.median(x[run])))-direction*3
        ext = 0
        for end,step in ((lines.min(),-1),(lines.max(),1)):
            yy = end+step*np.arange(1,7)
            yy = yy[(yy>=0)&(yy<depth.shape[0])]
            patch = depth[yy,max(0,xm-3):xm+4]
            ext = max(ext,int((np.sum((patch>.5)&(patch<5.)&(abs(patch-zn)<.15),1)>=2).sum()))
        if ext>=3:
            candidates.append(dict(side='left' if direction==1 else 'right',sign=direction,
                near_m=zn,far_m=zf,u=float(np.median(x[run])),width_px=width,rows=len(lines),
                run=len(run),extension=ext,nominal_px=float(disp)))
    return max(candidates,key=lambda c:c['run']*c['nominal_px'],default=None)


class Signal(signal.LiveSignal):
    enabled = False

    def interior_cue(self,row,mask,z):
        if not self.enabled or not row['sam'] or not 0<row['score']<self.threshold:
            return None
        edge = boundary(mask,z,signal.F)
        if edge is None:
            return None
        return dict(backed=True,actions=[],occlusion=edge)


def reveal(edge,frame,xy,f):
    """Expected additional width on the far plane in original image pixels."""
    pos,R,_=frame
    rel = np.asarray(xy)-pos[:2]
    forward = rel@R[:2,2]
    lateral = rel@R[:2,0] - (edge['u']-319.5)*forward/f
    zn,zf = edge['near_m'],edge['far_m']
    # Similar triangles through the foreground boundary. Do not extrapolate
    # beyond that plane, behind the camera, or into a near-contact position.
    return np.where((forward<=zn-.35)&(forward>=-.25),
                    edge['sign']*lateral*f*(zf-zn)/(zf*np.maximum(.35,zn-forward)),0.)


def veto_stalls(grid, failures, current):
    """Remove the untraversed part of a stalled step, never free a cell.

    This is local to the transit. A refused route without evidence of a
    short forward step rejects a waypoint, not a new obstacle.
    """
    for _,stall in failures:
        if stall is None:
            continue
        pos,heading=stall
        for d in np.arange(.10,.26,live.route.CELL):
            i,j=live.route.cell(pos+d*live.tg.unit(heading))
            if 1<=i<grid.shape[0]-1 and 1<=j<grid.shape[1]-1:
                for a in range(i-1,i+2):
                    for b in range(j-1,j+2):
                        if (a,b)!=live.route.cell(current):
                            grid[a,b]=False


def staging(g, frames, origin, current, edge, points, report, failures=()):
    """Select a transit waypoint, never an observation certificate or a STOP."""
    route,local=live.route,live.local
    vol=local._Volume(g,current)
    keys,trail=local._keys(frames,g['center'],g['height'])
    for i in keys:
        vol.integrate(*frames[i])
    free,_=vol.navigation(current,trail,report)
    veto_stalls(free,failures,current)
    cells=np.argwhere(free)
    xy=(cells-route.O)*route.CELL
    anchor=np.median(points,axis=0)
    r=np.linalg.norm(xy-anchor[:2],axis=1)
    r0=np.linalg.norm(origin[0][:2]-anchor[:2])
    move=np.linalg.norm(xy-current,axis=1)
    gain=reveal(edge,origin,xy,g['focal'])
    slack=distance_transform_edt(free)[tuple(cells.T)]*route.CELL
    # A transverse baseline is required. Getting closer alone cannot qualify.
    min_gain=max(2.,edge['width_px']*.1)
    use=(gain>min_gain)&(move>.25)&(r>=1.)&(r<r0+.25)&(slack>=.10)
    for rejected,_ in failures:
        use &= np.linalg.norm(xy-rejected,axis=1)>=.15-1e-10
    report.update(screened=int(use.sum()),threshold_px=min_gain)
    if not use.any():
        return free,None
    xy,r,move,gain,slack=(a[use] for a in (xy,r,move,gain,slack))
    # Rank by projected size and newly exposed width, saturating the latter
    # at one estimated object extent. Clear standing room breaks close ties.
    width=edge['width_px']
    scale=2*np.log(r0/r)
    opening=np.log1p(np.minimum(gain/width,max(g['size'][:2])*g['focal']/edge['far_m']/width))
    score=scale+opening-.10*move-.2*np.maximum(0,1-slack/.25)
    for i in np.argsort(-score)[:128]:
        if score[i]<=0:break
        cam=np.r_[xy[i],g['height']]
        blocked,unknown=vol.trace(cam[None],(anchor-cam)[None],g)
        if blocked[0]:continue
        path=route.search(free,route.cell(current),route.cell(xy[i]))
        if not path:continue
        length=sum(math.dist(a,b)*route.CELL for a,b in zip(path,path[1:]))
        if length>1.6*move[i]+.5:continue
        report.update(predicted_px=gain[i],range_m=r[i],travel_m=length,
                      probe_ray_unknown=bool(unknown[0]),score=score[i])
        return free,xy[i]
    return free,None


class Controller(evidence.Controller):
    signal_type=Signal

    def decide(self):
        p=self.policy
        self.signal.enabled=not p._object_map.has_object(p._target_object)
        self.signal.threshold=p._coco_threshold
        return super().decide()

    def plan_round(self):
        super().plan_round()
        self.preparing = (self.t==self.begin and 'occlusion' in self.g)
        self.probe_goal=None
        if self.preparing:
            self.probe_failures=[]
            self.edge=self.g['occlusion']
            self.ref_frame=self.frames[-1]
            self.seed_points=self.points.copy()
            self.log('occlusion_cue',boundary=self.edge)
            (self.dst/f'cue_{self.t}.png').write_bytes(live.shot_data(self.rgb))

    def advance(self):
        if self.phase!='plan' or not self.preparing:
            return super().advance()
        p=self.policy
        if not p._done_initializing:
            self.log('retain_during_scan',source=self.begin)
            return None
        # Only hand control back to a live native target, never create one.
        if p._object_map.has_object(p._target_object):
            self.log('native_available',source=self.begin)
            return self.finish('native_target_available')
        if self.t-self.begin>=min(32,self.available):
            self.log('probe_end',reason='time_limit')
            self.preparing=False
            return super().advance()
        if self.probe_goal is None:
            report={}
            self.free,self.probe_goal=staging(self.g,self.frames,self.ref_frame,self.xy,
                                             self.edge,self.seed_points,report,self.probe_failures)
            self.log('parallax_plan',goal=self.probe_goal,detail=report)
            if self.probe_goal is None:
                self.preparing=False
                return super().advance()
            self.waypoints=[]
            self.visited={}
        goal=self.probe_goal
        def acceptable(x):
            return reveal(self.edge,self.ref_frame,x,self.f)>=max(2.,.1*self.edge['width_px'])
        anchor=np.median(self.seed_points,axis=0)[:2]
        if not self.arrived(goal,acceptable):
            face=30*round(live.heading(*(anchor-goal))/30)
            previous=self.last_forward
            action=self.motor(goal,face,acceptable)
            if action is not None:return action
            if len(self.probe_failures)<self.max_station_replacements:
                stalled=(previous is not None and previous[0]+1==self.t
                         and math.dist(previous[1],self.xy)<.20)
                veto=(self.xy.copy(),self.yaw) if stalled else None
                self.probe_failures.append((goal.copy(),veto))
                self.log('probe_replan',xy=self.xy,goal=goal,stall=veto,
                         replacement=len(self.probe_failures),remaining=self.available-(self.t-self.begin))
                self.probe_goal=None
                return self.advance()
            self.log('probe_end',reason='route_or_safety')
        else:
            orient=live.yaw_action(self.yaw,live.heading(*(anchor-self.xy)))
            if orient:return orient
            self.log('probe_end',reason='arrived',xy=self.xy,
                     reveal_px=float(reveal(self.edge,self.ref_frame,self.xy,self.f)))
            (self.dst/f'probe_{self.t}.png').write_bytes(live.shot_data(self.rgb))
        self.preparing=False
        return super().advance()


def install(dst):
    reconcile.install(dst,use_latest=True,controller_type=Controller)


class RegionalController(Controller):
    region_priority=True


def install_regions(dst):
    reconcile.install(dst,use_latest=True,controller_type=RegionalController)


class MeasuredController(RegionalController):
    consider_measured=True


def install_measured(dst):
    reconcile.install(dst,use_latest=True,controller_type=MeasuredController)


class GroundedController(MeasuredController):
    local_floor = True
    ray_regions = True


def install_grounded(dst):
    reconcile.install(dst,use_latest=True,controller_type=GroundedController)
