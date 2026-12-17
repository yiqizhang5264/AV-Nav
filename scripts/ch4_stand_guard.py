"""Measured-depth feasibility gates for one flat-floor observation task.
No scene labels, navmesh, simulated teleports or future frames.
"""
import math
import numpy as np
from scipy.spatial import cKDTree
import ch4_trip_geometry as tg
import ch4_view_route as route
from ch4_body_clearance import DepthAudit


def ray_error(g,xy,desired):
    r,angle=tg.polar(g,np.asarray(xy))
    error=route.turn(angle-desired)
    # Distance to the ideal half-line, not an infinite line.
    offset=r*abs(math.sin(math.radians(error))) if abs(error)<90 else r
    return dict(angle=angle,error=error,r=r,cross_m=offset)


def ray_candidates(g,goal,free,invalid,locked,aim):
    """Nearest radius first. Every planned point lies on the requested ray."""
    candidates=[]
    stats=dict(samples=0,open_cells=0,framed=0)
    unit=tg.unit(g['front_yaw_deg']+goal['angle'])
    for r in sorted(np.arange(60,451)/100., key=lambda v:abs(v-goal['r'])):
        x=g['center']+unit*r
        stats['samples']+=1
        if (not free[route.cell(x)] or any(math.dist(x,p)<.15 for p in invalid)
                or any(math.dist(x,p)<.20 for p in locked)):continue
        stats['open_cells']+=1
        shot=aim(x)
        if not shot:continue
        stats['framed']+=1
        candidates.append(dict(xy=x,angle=goal['angle'],r=r,dev=abs(r-goal['r']),**shot))
    return candidates,stats


def explain_ray(g,goal,free,invalid,locked):
    """Passively separate open space from framing with native camera actions."""
    d=tg.unit(g['front_yaw_deg']+goal['angle'])
    opened,framed,both=[],[],[]
    for cm in range(60,451):
        xy=g['center']+d*(cm/100.)
        valid=(free[route.cell(xy)] and not any(math.dist(xy,p)<.15 for p in invalid)
               and not any(math.dist(xy,p)<.20 for p in locked))
        if valid:opened.append(cm)
        if tg.aims(g,xy):
            framed.append(cm)
            if valid:both.append(cm)
    return dict(open_cm=opened,frame_cm=framed,intersection_cm=both)


def confirm_profile(point,foot,h,centers,rotations,depth,f,near,far):
    """Check the body axis at four heights using unfilled rays. Unknown is not a pass."""
    p=np.array([np.r_[point,foot+h*w] for w in (.125,.375,.625,.875)])
    q=(p[None]-centers[:,None,:])@rotations
    z=-q[:,:,2]
    u=np.rint((f*q[:,:,0]/np.maximum(z,.05)+319.5)/4).astype(int)
    v=np.rint((239.5-f*q[:,:,1]/np.maximum(z,.05))/5).astype(int)
    H,W=depth.shape[1:]
    valid=(u>=0)&(v>=0)&(u<W)&(v<H)&(z>=near)&(z<far)
    d=depth[np.arange(len(depth))[:,None],v.clip(0,H-1),u.clip(0,W-1)]
    return ((d>z)&(d<far)&valid).sum(axis=0).tolist()


class StandGuard(DepthAudit):
    def __init__(self,*args):
        super().__init__(*args)
        self.records=[]
        self.history=[]
        self._cache=None
        self.stood=[np.zeros(2)]

    def observe(self,obs,t,R,grid):
        super().observe(obs,t,R,grid)
        self._cache=None
        xyz=(t-self.origin)@self.frame
        if abs(xyz[2]-self.h)>.12:return
        self.records.append((xyz,self.frame.T@R,obs['depth'][::5,::4].copy()))
        self.stood.append(xyz[:2])
        if np.linalg.norm(xyz[:2])<5:
            self.history.append((xyz[:2],xyz[2],R.T@self.frame,obs['depth'][::4,::4].copy()))

    def history_init(self,grid,prior):
        archive=dict(zip(['xy','h','mat','z'],[np.array(q) for q in zip(*self.history)]))
        archive['ray']=grid[::4,::4]
        return tg.infer(prior,archive)[0]

    def evidence(self,point,foot):
        if self._cache is None:
            self._cache=[np.asarray(a) for a in zip(*self.records)]
        refs=confirm_profile(point,foot,self.h,*self._cache,self.params['focal'],self.near,self.far)
        fc=np.r_[point,foot]
        on_floor=False
        for tree in reversed(self.raw):
            inds=tree.query_ball_point(fc,self.r)
            if not inds:continue
            dz=tree.data[inds,2]-foot
            if ((dz<=0)&(dz>=-.12)).any():
                on_floor=True
                break
        # Only already-traversed body centres provide direct support for unobserved rays.
        walked=any(math.dist(point,x)<=route.CELL for x in self.stood)
        return dict(rays=refs,floor=on_floor,visited=walked,
                    known=bool(walked or (on_floor and min(refs)>0)))

    def assess(self,a,b,foot):
        result=self.check(a,b,foot)
        samples=[np.asarray(b)] if math.dist(a,b)<1e-6 else [(np.asarray(a)+b)*.5,np.asarray(b)]
        result['profile']=[self.evidence(q,foot) for q in samples]
        result['hit']=bool(result['tsdf']['n'] or result['raw']['n'])
        result['supported']=all(v['known'] for v in result['profile'])
        result['allow']=result['supported'] and not result['hit']
        return result

    def route_mask(self,base,foot,start):
        # A disposable check on the planner's candidate cells only. Preserve the old 2D map.
        self.check(start,start,foot)
        cells=np.argwhere(base)
        xy=route.CELL*(cells-route.O)
        near=np.linalg.norm(xy-start,axis=1)<6.
        cells,xy=cells[near],xy[near]
        pts=[self.last]+[tree.data for tree in self.raw]
        occ=np.vstack([p[(p[:,2]>foot)&(p[:,2]<=foot+self.h),:2] for p in pts])
        if not len(occ):return base.copy()
        # Deduplicate for the lattice search only. Real motion uses exact sweep on measured points.
        pts=np.unique(np.rint(occ*200).astype(np.int32),axis=0)/200.
        collision=cKDTree(pts).query(xy,distance_upper_bound=self.r)[0]<=self.r
        ok=base.copy()
        ok[tuple(cells[collision].T)]=False
        ok[route.cell(start)]=base[route.cell(start)]
        return ok
