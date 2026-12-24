"""Target-local room and visibility proposal from measured, causal RGB-D frames.

All XY are metres in the episode floor's forward/left frame. Camera axes are
world coordinates of right, down, forward (columns). No simulator calls.
Unknown cells cannot certify free space. Rendered RGB-D is still required at
the actual arrival, before the station can be included in the final review.
"""
import math
import numpy as np
from scipy import ndimage as ndi

import ch4_trip_geometry as tg
import ch4_view_route as route
import ch4_sector_review as review

G = route.CELL                       # floor grid and local voxel, 5 cm
RADIUS = .18                         # HM3Dv1 body radius
BODY_H = .88                         # height above the current floor
LIMIT = 4.5                          # farthest standing distance considered
DEPTH = (.5, 5.)
MAX_KEYS = 64
FULL = (route.N, route.N)


def _angles(g, xy, yaw_offset):
    d = np.asarray(g['center']) - xy
    bearing = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    return 30 * np.rint((bearing - yaw_offset) / 30) + yaw_offset


def _framing(g, xy, yaw_offset=0.):
    """Batch-select a discrete shot using all 8 corners and camera clipping planes."""
    bearing = _angles(g, xy, yaw_offset)
    xyz = g['feature_hull'] if 'feature_hull' in g else tg.corners(g)
    if 'feature_hull' in g:
        # The final association certificate still needs a valid corner depth.
        # Unmeasured x/y extents are not evidence of image truncation.
        box=tg.corners(g)
        delta=box[None,:,:2]-xy[:,None,:]
        heights=box[None,:,2]-g['height']
    rel = xyz[None, :, :2] - xy[:, None, :]
    h = xyz[None, :, 2] - g['height']
    best = np.full(len(xy), np.inf)
    yaw = np.zeros(len(xy))
    pitch = np.zeros(len(xy))
    margin = np.zeros(len(xy))
    for dy in (0, -30, 30):
        y = (bearing + dy + 180) % 360 - 180
        c, s = np.cos(np.radians(y[:, None])), np.sin(np.radians(y[:, None]))
        forward = c * rel[:, :, 0] + s * rel[:, :, 1]
        right = s * rel[:, :, 0] - c * rel[:, :, 1]
        for tilt in (0, -30, 30, -60, 60):
            cp, sp = tg.unit(tilt)
            z = cp * forward + sp * h
            scale = g['focal'] / np.maximum(.00001, z)
            u = .5 + right * scale / 640
            v = .5 - (h * cp - forward * sp) * scale / 480
            l, t = u.min(1), v.min(1)
            r, b = u.max(1), v.max(1)
            edge = np.minimum.reduce((l, t, 1-r, 1-b))
            err = np.hypot(l+r-1, t+b-1) / 2
            pick = (edge >= 0) & (z.min(1) >= DEPTH[0]) & (z.max(1) <= DEPTH[1]) & (err < best)
            if 'feature_hull' in g:
                cz=cp*(c*delta[:,:,0]+s*delta[:,:,1])+sp*heights
                pick &= (cz.min(1)>=DEPTH[0]) & (cz.max(1)<=DEPTH[1])
            best[pick], yaw[pick], pitch[pick], margin[pick] = err[pick], y[pick], tilt, edge[pick]
    return np.isfinite(best), yaw, pitch, margin


def aim(g, xy, yaw_offset=0.):
    """Best complete projection at the measured location. Live checks still apply."""
    xy = np.asarray(xy, float)
    ok, y, p, _ = _framing(g, xy[None], yaw_offset)
    if not ok[0]:return None
    if 'feature_hull' in g:
        return tg.frame(g,xy,y[0],float(p[0]),vertices=g['feature_hull'])
    return tg.frame(g, xy, y[0], float(p[0]))


def _keys(frames, center, h):
    """Keep a bounded set of distinct, same-floor camera poses in acquisition order."""
    poses = {}
    trail = []
    for i, (x, R, _) in enumerate(frames):
        x, R = np.asarray(x), np.asarray(R)
        if abs(x[2]-h) > .12:
            continue
        trail.append(x[:2])
        r = np.linalg.norm(x[:2]-center)
        if r > LIMIT + DEPTH[1] + 1:
            continue
        key = tuple(np.rint(np.r_[x[:2]/.18, R[:, 2]/.22]).astype(int))
        faces = (center-x[:2]) @ R[:2, 2] / max(.01,r)
        poses[key] = (r + 1.5*(1-faces), -i)
    indices = sorted(-j for _,j in sorted(poses.values())[:MAX_KEYS])
    if trail and len(frames)-1 not in indices and abs(frames[-1][0][2]-h) <= .12:
        indices = indices[:MAX_KEYS-1] + [len(frames)-1]
    return indices, np.asarray(trail).reshape(-1, 2)


def _doors(wall):
    """Temporary line closures between supported wall ends. Leave navigation unchanged."""
    wall = ndi.binary_dilation(wall, iterations=1)
    cut = np.zeros_like(wall)
    for diag in (False, True):
        n = 19 if diag else 27
        flank = 3 if diag else 5
        for transpose in (False,True):
            def line(sz):
                if diag:
                    a = np.eye(sz,dtype=bool)
                    return a[::-1] if transpose else a
                return np.ones((sz,1) if transpose else (1,sz),bool)
            stable = ndi.binary_opening(wall,structure=line(flank))
            gap = ndi.binary_closing(stable,structure=line(n)) & ~wall
            cut |= ndi.binary_opening(gap,structure=line(6 if diag else 9))
    return cut


def _within(mask, radius):
    if not mask.any():
        return np.zeros_like(mask)
    return ndi.distance_transform_edt(~mask) * G <= radius + 1e-8


class _Volume:
    def __init__(self, g, start, *, local_floor=False):
        self.low_returns = [] if local_floor else None
        self.center = np.asarray(g['center'],float)
        self.h = float(g['height'])
        self.focal = float(g['focal'])
        self.n = int(math.ceil(max(LIMIT + 1.25, math.dist(start,self.center) + .5) / G))
        self.lower = np.r_[np.rint(self.center/G).astype(int)-self.n, 0]
        self.origin = self.lower * G
        self.origin[2] = self.h-BODY_H
        zmax = max(2.5,g.get('bottom_z_m',0.)-self.origin[2] + g['size'][2] + .25)
        self.shape = np.array([2*self.n+1,2*self.n+1,int(math.ceil(zmax/G))+1])
        self.hit = np.zeros(self.shape,bool)
        self.clear = np.zeros_like(self.hit)
        self.floor = np.zeros(self.shape[:2],bool)
        self.footsteps = np.zeros_like(self.floor)
        y,x = np.mgrid[2:480:4,2:640:4]
        self.rays = np.stack(((x+.5-320)/self.focal,(y+.5-240)/self.focal,np.ones_like(x)),2).astype(np.float32)

    def integrate(self, x, R, depth):
        """Keep real depth returns; carve only the ray segments preceding each return."""
        x, R = np.asarray(x,float), np.asarray(R,float)
        depth = np.asarray(depth).reshape(480,640)
        z = depth[2::4,2::4]
        valid = (z > DEPTH[0]) & (z < DEPTH[1]) & np.isfinite(z)
        if not valid.any():
            return
        rays = self.rays @ R.astype(np.float32).T
        points = x + rays[valid] * z[valid,None]
        cells = np.rint((points-self.origin)/G).astype(np.int32)
        valid_xy = ((cells[:,:2]>=0)&(cells[:,:2]<self.shape[:2])).all(1)
        above = points[:,2]-self.origin[2]
        if self.low_returns is not None:
            # Search below the nominal datum by at most one movement step.
            # Positive obstacles are never reinterpreted as support.
            probe = valid_xy & (above >= -.25) & (above <= .035)
            if probe.any():
                self.low_returns.append(np.c_[cells[probe,:2], above[probe]])
        floor = valid_xy & (np.abs(above)<=.035)
        self.floor[tuple(cells[floor,:2].T)] = True
        objects = valid_xy & (above>.035) & (cells[:,2]<self.shape[2])
        self.hit[tuple(cells[objects].T)] = True
        v = valid[::2,::2]
        t = z[::2,::2][v]
        if not len(t):
            return
        dirs = rays[::2,::2][v]
        offset = ((x-self.origin)/G).astype(np.float32)
        # Axial samples at the midpoints of 5 cm bins, with a half-cell surface exclusion.
        dz = np.arange(.5, t.max()/G, dtype=np.float32)
        keep = ((dz[None,:]+.5)*G < t[:,None])
        ids=[]
        for axis in range(3):
            idx=np.rint(dirs[:,axis,None]*dz[None,:]+offset[axis]).astype(np.int32)
            keep &= (idx>=0)&(idx<self.shape[axis])
            ids.append(idx)
        self.clear[tuple(i[keep] for i in ids)] = True

    def navigation(self, start, trail, report, *, regional=False, region_geometry=None):
        """Use a robot-height band plus real surfaces below it and explicit support."""
        cells = np.rint((trail-self.origin[:2])/G).astype(int)
        cells = cells[((cells>=0)&(cells<self.shape[:2])).all(1)]
        self.footsteps[tuple(cells.T)] = True
        walked = _within(self.footsteps,RADIUS)
        top = int(round(BODY_H/G))
        self.clear[:,:,:top+1] |= walked[:,:,None]
        self.clear[self.hit] = False
        floor = _within(self.floor,RADIUS)
        probes = np.rint(BODY_H*np.array([.125,.375,.625,.875])/G).astype(int)
        profile = self.clear[:,:,probes].all(2)
        wall = self.hit[:,:,int(.5/G):top+1].any(2) & self.hit[:,:,int(1.25/G):].any(2)
        body = self.hit[:,:,1:top+1].any(2)
        if self.low_returns is not None:
            from ch4_floor_region import ground_patch
            patch = ground_patch(self.low_returns, walked, body, G, RADIUS, report)
            floor |= patch
        unblocked = ~_within(body,RADIUS)
        known = self.clear[:,:,int(.5/G):top+1].any(2)
        supported = (profile & floor) | _within(self.footsteps,G)
        road = (known | walked) & unblocked
        # A measured traversed centre is positive navigability evidence even on a grid boundary.
        road |= self.footsteps & ~body
        here = np.rint(np.asarray(start)/G).astype(int)-self.lower[:2]
        road[tuple(here)] = True
        xy = np.indices(road.shape).transpose(1,2,0) + self.lower[:2] + route.O
        inside = ((xy>=0)&(xy<route.N)).all(2)
        road &= inside
        labels,_ = ndi.label(road)
        road &= labels == labels[tuple(here)]
        grid = np.zeros(FULL,bool)
        grid[tuple(xy[road].T)] = True
        cuts = _doors(wall) & road
        split,nroom = ndi.label(road & ~cuts)
        ok = road & supported & unblocked & ~cuts
        candidate = np.argwhere(ok)
        report.update(road_cells=int(road.sum()),wall_cells=int(wall.sum()),door_cells=int(cuts.sum()),
                      possible_rooms=int(nroom),body_supported=int(len(candidate)),
                      observed_surfaces=int(self.hit.sum()),observed_clear=int(self.clear.sum()))
        if regional:
            # A doorway partitions the map for preference only. Keep the
            # original support, obstacle inflation and connected-road tests.
            self.regions=split
            self.preferred=0
            if region_geometry is not None:
                from ch4_floor_region import sight_regions
                self.preferred, visible = sight_regions(self, region_geometry, road, split,
                    here, start, ok, report, G, RADIUS, LIMIT)
                candidate = np.argwhere(ok & visible)
                report['visible_supported'] = len(candidate)
            elif len(candidate):
                nearest=candidate[np.argmin(np.linalg.norm(candidate-self.n,axis=1))]
                self.preferred=int(split[tuple(nearest)])
            report.update(preferred_region=self.preferred,current_region=int(split[tuple(here)]))
            # A measured standing pose may be on a provisional cut itself.
            # Never open an untraversed portal or override a body collision.
            if (cuts[tuple(here)] and supported[tuple(here)] and unblocked[tuple(here)]
                    and (region_geometry is None or visible[tuple(here)])):
                candidate=np.vstack((candidate,here))
            xy=self.origin[:2]+candidate*G
            at_start=(candidate==here).all(1)
            xy[at_start]=start
            report['current_supported']=bool(at_start.any())
            return grid,xy
        if len(candidate) and nroom>1:
            # Nearest supported region to the estimated object. The path may cross its door.
            which = np.argmin(np.linalg.norm(candidate-self.n,axis=1))
            rid = split[tuple(candidate[which])]
            candidate = candidate[split[tuple(candidate.T)]==rid]
        return grid, self.origin[:2]+candidate*G

    def support(self,g):
        """Trace to measured object support. Use geometry-only proxy if no association was supplied."""
        surface = g.get('surface')
        fallback = surface is None or not np.size(surface)
        if fallback:
            p = self.origin + np.argwhere(self.hit)*G
        else:
            p = np.asarray(surface,float).reshape(-1,3)
        xy = p[:,:2]-self.center
        L,D,H = np.asarray(g['size'])
        z = p[:,2]-g.get('bottom_z_m',0.)
        good = ((np.abs(xy @ g['tangent'])<=L/2+G)&(np.abs(xy @ g['front'])<=D/2+G)
                &(z>=0.)&(z<=H+G))
        p=p[good]
        if not len(p):
            return [],fallback
        # Separate vertical bands, with deterministic samples along the object's major axis.
        p=p[np.argsort(p[:,2])]
        groups=[]
        for band in np.array_split(p,2):
            if not len(band):
                return [],fallback
            band=band[np.argsort((band[:,:2]-self.center)@g['tangent'])]
            groups.append(band[np.linspace(0,len(band)-1,min(5,len(band))).astype(int)])
        return groups,fallback

    def trace(self,start,delta,g=None):
        """Independent external obstruction and unknown-space checks on a batch of rays."""
        cap=np.linalg.norm(delta,axis=1)
        # At most half a voxel per sample, with an exact midpoint on every ray.
        n=2*np.maximum(1,np.ceil(cap/G).astype(int))
        t=np.minimum(1.,np.arange(1,n.max()+1)[None,:]/n[:,None])
        check=(1-t)*cap[:,None]>.5*G
        pos=start[:,None,:]+delta[:,None,:]*t[:,:,None]
        if g is not None:
            # First entry into the estimated target envelope removes normal self-occlusion.
            xy=pos[:,:,:2]-self.center
            L,D,H=g['size']
            z=pos[:,:,2]-g.get('bottom_z_m',0.)
            inside=((np.abs(xy@g['tangent'])<=L/2+G/2)&(np.abs(xy@g['front'])<=D/2+G/2)
                    &(z>=-G/2)&(z<=H+G/2))
            check &= ~np.maximum.accumulate(inside,axis=1)
        else:
            check &= pos[:,:,2]-self.origin[2]>.05
        idx=np.rint((pos-self.origin)/G).astype(np.int32)
        valid=((idx>=0)&(idx<self.shape)).all(2)
        I=tuple(np.clip(idx,0,self.shape-1).transpose(2,0,1))
        blocked=(check&valid&self.hit[I]).any(1)
        unknown=(check&(~valid|~self.clear[I])&~self.hit[I]).any(1)
        return blocked,unknown

    def visibility(self,g,xy,yaw,pitch,support,*,strength=None):
        n=len(xy)
        cam=np.column_stack((xy,np.full(n,self.h)))
        hits=np.zeros(n,bool)
        unknown=np.zeros(n,bool)
        for samples in support:
            rays=(samples[None,:,:]-cam[:,None,:]).reshape(-1,3)
            h,u=self.trace(np.repeat(cam,len(samples),0),rays,g)
            hits |= h.reshape(n,-1).all(1)
            unknown |= (h|u).reshape(n,-1).all(1)
            if strength is not None:
                strength[:]=np.minimum(strength,(~(h|u)).reshape(n,-1).mean(1))
        if 'feature_hull' in g:
            # No generic edge veto. The target support rays must still be known and clear.
            return np.select([hits,unknown],[1,2],default=0)
        # Trace both 32 px lateral bands to a 60 cm horizontal side clearance.
        y,p=np.radians(yaw),np.radians(pitch)
        s,c,sp,cp=np.sin(y),np.cos(y),np.sin(p),np.cos(p)
        front=np.column_stack((c*cp,s*cp,sp))
        right=np.column_stack((s,-c,np.zeros(n)))
        down=np.column_stack((sp*c,sp*s,-cp))
        ax=304/self.focal
        rays=np.array([(front+q*ax*right+r*down)*(.6/ax)
                       for q in (-1,1) for r in (-200/self.focal,0,200/self.focal)])
        h,u=self.trace(np.tile(cam,(6,1)),rays.reshape(-1,3))
        side_hit=h.reshape(6,n).any(0)
        side_unknown=u.reshape(6,n).any(0)
        return np.select([hits,unknown,side_hit,side_unknown],[1,2,3,4],default=0)


def _arcs(xy,g):
    """Polar union of successful cell footprints, unwrapped across the widest gap."""
    d=xy-g['center']
    a=(np.degrees(np.arctan2(d[:,1],d[:,0]))-g['front_yaw_deg']+180)%360-180
    seq=np.sort(a)
    start=seq[(np.argmax(np.diff(np.r_[seq,seq[0]+360]))+1)%len(seq)]
    a=np.where(a<start,a+360,a)
    delta=d[:,None,:]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*G/2
    ends=np.degrees(np.arctan2(delta[:,:,1],delta[:,:,0]))-g['front_yaw_deg']
    edges=a[:,None]+(ends-a[:,None]+180)%360-180
    union=[]
    for low,high in sorted(zip(edges.min(1),edges.max(1))):
        low,high=float(max(low,start)),float(min(high,start+360))
        if not union or low>union[-1][1]+1e-10:
            union.append([low,high])
        else:
            union[-1][1]=max(union[-1][1],high)
    union[-1][1]=float(max(a))
    return a,union


def _radius(g,theta):
    direction=theta+g['front_yaw_deg']
    offset=g.get('bottom_z_m',0)+g['size'][2]/2-g['height']
    unit=tg.unit(direction)
    for k in range(60,451):
        r=k/100
        if tg.frame(g,g['center']+r*unit,route.turn(direction+180),
                    math.degrees(math.atan2(offset,r)),.05):
            return r
    return None


def propose(g,frames,start,uid,track_id,target,round_id,t0,invalid=(),*,sector=None,
            regional=False,held=(),measured=None,local_floor=False,ray_regions=False):
    """Return a candidate plan, connected 5 cm route mask and JSON-compatible diagnostics."""
    info=dict(cell_m=G,voxel_m=G,radius_m=RADIUS,frames=len(frames),
              room_source='multi-height wall ends, provisional portal cuts',
              visibility_source='sampled pre-arrival rays; final live RGB-D checks required')
    def fail(reason):
        info['reason']=reason
        return None,grid,info
    grid=np.zeros(FULL,bool)
    center=np.asarray(g['center'],float)
    if not route.inside(route.cell(start)) or math.dist(start,center)>LIMIT+DEPTH[1]:
        return fail('outside_local_route_map')
    indices,trail=_keys(frames,center,g['height'])
    if not indices:
        return fail('no_floor_frames')
    vol=_Volume(g,start,local_floor=local_floor)
    for i in indices:
        vol.integrate(*frames[i])
    info.update(integrated_indices=indices,shape=vol.shape.tolist())
    grid,xy=vol.navigation(start,trail,info,regional=regional,region_geometry=g if ray_regions else None)
    if g.get('stall_veto'):
        # A short step is odometry evidence, not a new permanent obstacle.
        # Never open or reinstate any cell rejected by the 3-D body check.
        from ch4_occlusion import veto_stalls
        before=int(grid.sum())
        veto_stalls(grid,g['stall_veto'],start)
        info['excluded_after_stall']=before-int(grid.sum())
        xy=xy[np.asarray([grid[route.cell(p)] for p in xy],dtype=bool)]
    r=np.linalg.norm(xy-center,axis=1)
    use=(r>.5)&(r<=LIMIT)
    for pt in invalid:
        use &= np.linalg.norm(xy-pt,axis=1)>=.15-1e-10
    for pt in held:
        use &= np.linalg.norm(xy-pt,axis=1)>=.25-1e-10
    xy=xy[use]
    info['room_candidates']=len(xy)
    if not len(xy):
        if ray_regions and not info.get('visible_supported'):
            return fail('no_visible_supported_position')
        return fail('no_supported_position' if regional else 'no_same_room_support')
    fit,yaw,pitch,edge=_framing(g,xy,float(g.get('yaw_offset',0)))
    xy,yaw,pitch,edge=xy[fit],yaw[fit],pitch[fit],edge[fit]
    info['framed']=len(xy)
    if not len(xy):
        return fail('no_discrete_full_frame')
    support,proxy=vol.support(g)
    info['surface_proxy']=bool(proxy)
    if not support:
        return fail('no_measured_surface')
    strength=np.ones(len(xy))
    reasons=np.concatenate([vol.visibility(g,xy[k:k+192],yaw[k:k+192],pitch[k:k+192],support,
                                          strength=strength[k:k+192] if regional else None)
                            for k in range(0,len(xy),192)])
    for k,reason in enumerate(('eligible','support_blocked','support_unknown','side_blocked','side_unknown')):
        info[reason]=int(np.count_nonzero(reasons==k))
    valid=reasons==0
    if regional:
        here=np.flatnonzero(np.linalg.norm(xy-start,axis=1)<1e-7)
        info['current_check']=int(reasons[here[0]]) if len(here) else None
        if measured is not None:
            info['current_observation']=measured
            if len(here) and measured['usable']:
                shot=measured['shot']
                reason=vol.visibility(g,xy[here],np.array([shot['yaw']]),
                                      np.array([shot['pitch']]),support)[0]
                info['measured_ray_check']=int(reason)
                # Same physical position with a directly verified view. It
                # may compete, but may not bypass any original hard checks.
                if reason==0:
                    valid[here]=True
                    edge[here]=shot['edge']
                    strength[here]=min(measured['check']['bands'])
                    info['measured_candidate']=shot
        info['eligible_with_current']=int(valid.sum())
        labels=vol.regions[tuple(np.rint((xy-vol.origin[:2])/G).astype(int).T)]
        info['regions']={str(int(j)):[int((labels==j).sum()),int(((labels==j)&valid).sum())]
                         for j in np.unique(labels)}
    if not valid.any():
        return fail('no_observed_clear_view')
    xy,edge=xy[valid],edge[valid]
    rank=None
    if regional:
        from ch4_region_cost import options, station_rank
        options_by_xy=options(grid,start,xy,labels[valid],strength[valid],vol.preferred)
        reachable=np.array([tuple(p) in options_by_xy for p in xy])
        xy,edge=xy[reachable],edge[reachable]
        if not len(xy):return fail('no_connected_landing')
        rank=station_rank(options_by_xy)
    angles,arcs=_arcs(xy,g)
    info['arcs']=arcs
    if 'station_selector' in g:
        return g['station_selector'](g,grid,info,xy,angles,edge,uid,track_id,target,round_id,t0)
    if sector is None:
        refs=review.reference_angles(arcs)
    else:
        arcs,refs,detail=sector(g,arcs,angles,xy,start)
        info['sector90']=detail
        if not arcs:return fail('no_sector_support')
    if regional:
        info['landing_cells']=[list(map(int,route.cell(p))) for p,a in zip(xy,angles)
                               if any(lo<=a<=hi for lo,hi in arcs)]
    radii={a:_radius(g,a) for a in refs}
    if None in radii.values():
        return fail('ideal_range_undefined')
    info['references']=list(refs)
    info['ideal_radii']=[radii[a]for a in refs]
    candidates=[review.Station(tuple(map(float,p)),float(a),math.dist(p,center),float(e),True)
                for p,a,e in zip(xy,angles,edge)]
    plan=review.make_plan(uid,track_id,target,round_id,t0,arcs,radii.get,candidates,ideal_refs=refs,
                          station_rank=rank)
    if regional:
        info['selected']={slot:dict(options_by_xy[q.xy],loss=rank(q,a,radii[a]))
                          for slot,q,a in zip('ABC',plan.goals,refs)}
    info['shots']={k:aim(g,v.xy,float(g.get('yaw_offset',0)))for k,v in zip('ABC',plan.goals)}
    if info.get('measured_candidate'):
        for k,v in zip('ABC',plan.goals):
            if math.dist(v.xy,start)<1e-6:info['shots'][k]=info['measured_candidate']
    info['reason']='candidate_plan'
    return plan,grid,info
