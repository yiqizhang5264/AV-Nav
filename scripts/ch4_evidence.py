"""Opt-in budget continuity and measured-surface revalidation for BeliefMapNav.

A match in the floor ledger can only spend or defer a review budget. It never
creates a designated photo, a semantic verdict, a navigation goal or STOP.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial import cKDTree

import ch4_assoc as spatial
import ch4_assoc_policy as policy
import ch4_live_signal as signal
import ch4_sector_live as live
import ch4_trip_geometry as geometry


def compress(points):
    """One measured sample per 5 cm evidence cell, never a synthetic centroid."""
    p = np.asarray(points, float).reshape(-1,3)
    p = p[np.isfinite(p).all(axis=1)]
    _,idx = np.unique(np.rint(p/.05).astype(np.int32), axis=0, return_index=True)
    return p[idx]


def project(points, view):
    q = (points-view['pose']) @ view['axes']
    z = q[:,2]
    uv = q[:,:2]*float(view['f'])/np.maximum(.01,z[:,None])+[320,240]
    good = (z>.5)&(z<5)&(uv>=0).all(axis=1)&(uv<[640,480]).all(axis=1)
    return uv, z, good


def support(points, view):
    """Surface-to-frame agreement plus reverse 3-D coverage. Camera translation
    is optional for reidentification, unlike independent final verification."""
    if view is None or not len(points) or not np.any(view['mask']):
        return dict(status='unknown',possible=False)
    p = compress(points)
    cloud = compress(spatial.photo_cloud(view)[0])
    if not len(p) or not len(cloud):
        return dict(status='unknown',possible=False)
    uv,z,inside = project(p,view)
    k = np.flatnonzero(inside)
    x,y = np.floor(uv[k]).astype(int).T
    pix = y*640+x
    if len(k):
        sort = np.lexsort((z[k],pix))
        pick = sort[np.r_[True, np.diff(pix[sort])!=0]]
        k,x,y = k[pick],x[pick],y[pick]
    depth = view['depth'][y,x]
    valid = np.isfinite(depth)&(depth>.5)&(depth<5)
    same = valid & (np.abs(z[k]-depth)<=.08)
    free = valid & (z[k]<depth-.08)
    hits = int((same & view['mask'][y,x]).sum())
    reverse = int(np.isfinite(cKDTree(p).query(cloud,distance_upper_bound=.08)[0]).sum())
    a = hits/max(int(same.sum()),1)
    b = int(free.sum())/max(int((same|free).sum()),1)
    ratios = [hits/len(p),reverse/len(cloud)]
    conflict = (free.sum()>=24 and b>.10) or (same.sum()>=24 and a<.40)
    strong = min(hits,reverse)>=24 and min(ratios)>=.05 and a>=.60 and b<=.10
    status = 'conflict' if conflict else ('linked' if strong else 'unknown')
    return dict(status=status,possible=bool(min(hits,reverse)>=6 and max(ratios)>=.05),
                source=len(p),current=len(cloud),matches=hits,reverse=reverse,
                coverage=ratios,agreement=a,free=b)


@dataclass
class Budget(live.ReviewBudget):
    anchors: tuple
    transient: object = None


def resolve(ledger, candidate, view, xy, t):
    """Conservative, per-floor correspondence. Weak links never merge IDs."""
    keys = set(map(tuple,candidate['associated_boxes']))
    report = {}
    strong,possible = [],[]
    for k,old in ledger.items():
        scores = [support(a,view) for a in old.anchors]
        same = any(v['status']=='linked' for v in scores)
        conflict = any(v['status']=='conflict' for v in scores)
        gap = math.dist(candidate['center'],old.center)
        source = not keys.isdisjoint(old.boxes)
        # Short-lived evidence at release can veto a second allocation. It
        # cannot create a positive correspondence or enter a cloud/manifest.
        recent = t-old.t<20 or math.dist(xy,old.xy)<.5
        last = support(old.transient,view) if recent and old.transient is not None else None
        report[k] = dict(scores=scores,last=last,source=source,gap=gap,rounds=old.rounds)
        if same and not conflict:
            strong.append(old)
        elif source or gap<.45 or any(v['possible'] for v in scores) or (last and last['possible']):
            possible.append(old)
    if len(strong)+len(possible)>1:
        return None,'ambiguous_history',report
    if possible:
        return None,'uncertain_identity',report
    if not strong:
        return None,None,report
    old = strong[0]
    if old.rounds>=3:
        return old,'round_limit',report
    if t-old.t<20 or math.dist(xy,old.xy)<.5:
        return old,'no_new_baseline',report
    return old,None,report


def observation(frame,box,f):
    if box.get('mask') is None:
        return None
    mask = signal._surface(frame,box)
    if mask is None:
        return None
    pose,axes,d = frame
    return dict(pose=pose,axes=axes,depth=d,mask=mask,f=f,
                raw_mask=np.asarray(box['mask']).squeeze()>0)


def edge(mask):
    return bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())


def surface_check(g,history,views,*,single_reference=None):
    """Only x/y overrun of a *hypothesized* corner is revisable. Require the
    independently measured union in-frame, confirmed depth, and a closed mask.
    The original all-pairs association gate is still required before inference."""
    result = {}
    single=single_reference is not None
    if (single and len(views)!=1) or (not single and len(views)<2):
        return 'insufficient_views',result
    clouds = []
    for v in views.values():
        if v is None or not np.any(v['mask']):
            return 'unbound_surface',result
        mask = v['mask']
        depth = v['depth'][mask]
        if not np.all(np.isfinite(depth)&(depth>.5)&(depth<5)):
            return 'unknown_surface',result
        if edge(mask) or edge(v.get('raw_mask',mask)):
            return 'observed_truncation',result
        clouds.append(spatial.photo_cloud(v)[0])
    if not len(history) or not np.isfinite(history).all():
        return 'missing_history',result
    # The live tracker may have incorporated the current exposure already.
    # It can veto bad framing, but cannot provide identity support for itself.
    reference=spatial.photo_cloud(single_reference)[0] if single else history
    measured = np.vstack([history,reference,*clouds] if single else [history,*clouds])
    anchored = 0
    for name,v in views.items():
        uv,z,inside = project(measured,v)
        corners,cz,_ = project(geometry.corners(g),v)
        overflow = np.maximum(0.,np.r_[-corners.min(0),corners.max(0)-[640,480]])
        info = result[name] = dict(overrun_px=overflow.tolist(),
                outside=int((~inside).sum()),corner_depth=[float(cz.min()),float(cz.max())])
        if not np.isfinite(corners).all() or not np.isfinite(cz).all() or cz.min()<.5 or cz.max()>5.:
            return 'invalid_projected_depth',result
        if not inside.all():
            return 'measured_truncation',result
        link = info['link'] = support(reference,v)
        if link['status']=='linked':
            anchored+=1
        rows,cols = np.nonzero(v['mask'])
        info['box'] = [int(cols.min()),int(rows.min()),int(cols.max()+1),int(rows.max()+1)]
        if overflow.any():
            # A boundary only counts as observed when the immediate exterior
            # of the connected component is measured in the disputed direction.
            for i,(axis,shift) in enumerate(((1,1),(0,1),(1,-1),(0,-1))):
                if overflow[i]==0:
                    continue
                mask = v['mask']
                known = np.isfinite(v['depth'])&(v['depth']>.5)&(v['depth']<5)
                rim = np.roll(mask,-shift,axis=axis)&~mask
                if not rim.any() or not known[rim].all():
                    return 'unknown_boundary',result
    # Multi-station review still needs two anchors. A planned single requires
    # a strong link to its frozen trigger plus both directed checks below.
    if anchored<(1 if single else 2) or any(i['link']['status']=='conflict' or not i['link']['possible']
                         for i in result.values()):
        return 'unlinked_history',result
    return None,result


@dataclass(frozen=True)
class TriggerView:
    track: str
    floor_id: int
    t: int
    index: int
    view: dict


def trigger_view(c):
    indices=[i for t,i in c.lineage if t==c.t]
    if len(indices)!=1 or not 0<=indices[0]<len(c.boxes):
        return None
    i=indices[0]
    v=observation(c.frames[-1],c.boxes[i],c.f)
    if v is None:
        return None
    # One copy per activation. Keep no historical RGB and no mutable references.
    saved={k:np.array(v[k],copy=True) for k in ('pose','axes','depth','mask')}
    for a in saved.values():
        a.setflags(write=False)
    saved['f']=float(c.f)
    return TriggerView(c.track,id(c.floor),c.t,i,saved)


def image_support(mask,pairs):
    """Veto purely peripheral overlap, without trimming either mask or adding votes.

    Compare the middle half of the measured object and of each directional
    correspondence in the *current* photo. A projected fringe can correspond
    to adjacent furniture even when agreement and free-space tests pass.
    """
    y,x=np.nonzero(mask)
    pixels=np.column_stack((x,y))
    def band(points):
        return np.percentile(points,[25,75],axis=0)
    extent=band(pixels)
    result=dict(mask_xy=extent.tolist(),passed=True)
    for key,uv in [('H__A',pairs['H__A'][:,2:]),('A__H',pairs['A__H'][:,:2])]:
        inner=band(uv)
        low=np.maximum(extent[0],inner[0])
        high=np.minimum(extent[1],inner[1])
        # Require an actual match in the intersection, not just overlapping
        # bounding rectangles of two disjoint lobes.
        count=int(((uv>=low)&(uv<=high)).all(axis=1).sum())
        result[key]=dict(matched_xy=inner.tolist(),in_both=count)
        result['passed'] &= count>0
    return result


def history_link(anchor,current):
    """Single-image semantics, with an earlier geometric observation only."""
    ref=anchor.view
    distance=math.dist(ref['pose'][:2],current['pose'][:2])
    def orientation(v):
        x,y,z=v['axes'][:,2]
        return math.degrees(math.atan2(y,x)),math.degrees(math.atan2(z,math.hypot(x,y)))
    a,b=orientation(ref),orientation(current)
    angle=max(abs(live.route.turn(a[0]-b[0])),abs(a[1]-b[1]))
    pair={'H':ref,'A':current}
    meta=dict(mode='single_history',source_t=anchor.t,source_index=anchor.index,
              source_mask_sha=policy.sha(ref['mask'].tobytes()),source_depth_sha=policy.sha(ref['depth'].tobytes()),
              distance_m=distance,angle_deg=angle)
    # H is not a second designated station. A one-step turn may expose a
    # truncated object, but repeating the original pose adds no observation.
    if distance<.25-1e-5 and angle<30.-1e-3:
        return dict(meta,status='insufficient',reason='no_new_pose'),{},pair
    stats,pairs={},{}
    for key,src,dst in [('H__A',ref,current),('A__H',current,ref)]:
        stats[key],pairs[key]=spatial.direction(src,dst)
    votes=[s['status'] for s in stats.values()]
    state='conflict' if 'conflict' in votes else ('pass' if votes==['pass','pass'] else 'insufficient')
    if state=='pass':
        check=meta['image_support']=image_support(current['mask'],pairs)
        if not check['passed']:
            meta['reason']='peripheral_overlap'
            state='insufficient'
    return dict(meta,status='linked' if state=='pass' else state,
                edges={'H__A':state},details=stats,tau_m=.08),pairs,pair


class Controller(policy.Controller):
    # Initial goal plus at most two replacements per station per round.
    max_station_replacements = 2

    def plan_round(self):
        if self.t==self.begin:
            self.trigger_geometry=trigger_view(self)
        self.single_plan=None
        self.station_order=()
        super().plan_round()

    def plan(self,repair=False):
        ok=super().plan(repair)
        if ok and not repair:
            p=self.plan_doc
            self.station_order=tuple(self.queue)
            self.single_plan=(p.track_id,p.round_id,p.t0,p.representatives) if p.groups==('ABC',) else None
        return ok

    def accept_station(self,v):
        # Check the live, successfully reached prefix *before* an orientation
        # update can replace this plan. Never invoke this after a failed station.
        if len(self.queue)>1 and getattr(self,'station_order',()):
            photos=[dict(s) for s in (*self.exposures,v)]
            reason=self.assess(photos,prefix_order=self.station_order)
            detail=dict(track=self.track,rid=self.round,plan_key=self.plan_doc.key,
                        completed=[s['station'] for s in photos],remaining=self.queue[1:])
            if reason is None:
                self.log('early_confirmed',**detail)
                self.exposures=photos
                self.queue=[]
                self.pending=self.cached=None
                return self.begin_dock()
            # A partial non-positive is not a final negative. Keep the original
            # images and route intact, including the normal replanning decision.
            self.log('early_deferred',reason=reason,**detail)
        return super().accept_station(v)

    def correspondence(self,views):
        if len(views)==1:
            if set(views)!={'A'} or views['A'] is None:
                return dict(status='insufficient',reason='missing_single_surface'),{},{}
            return history_link(self.trigger_geometry,views['A'])
        return super().correspondence(views)

    def prior_budget(self,candidate):
        memory = getattr(self,'object_memory',None)
        if not self.shelved and memory is None:
            return None,None
        v = observation(self.frames[-1],self.boxes[candidate['index']],self.f)
        previous,why,proof = resolve(self.shelved,candidate,v,self.xy,self.t)
        if memory is not None:
            previous,why = memory.resolve(self.target,candidate,previous,why,self.xy,self.t)
        self.log('budget_check',track=previous.track if previous else None,reason=why,proof=proof)
        return previous,why

    def archive(self):
        previous = self.shelved.get(self.track)
        roots = previous.anchors if previous else ()
        anchors = (*roots,compress(self.points))
        # At most one cumulative anchor per activation (<= three per ID).
        transient = None
        if self.phase=='trip' and len(self.boxes)==1 and self.frames:
            last = observation(self.frames[-1],self.boxes[0],self.f)
            if last is not None and support(self.points,last)['possible']:
                transient = compress(spatial.photo_cloud(last)[0])
        self.shelved[self.track] = Budget(self.track,self.lineage.copy(),
            self.g['center'].copy(),self.xy.copy(),self.t,self.round,anchors,transient)
        memory = getattr(self,'object_memory',None)
        if memory is not None:
            report = memory.archive(self.target,self.shelved[self.track],
                                    self.trigger_geometry,self.origin_z)
            self.log('object_archive',**report)
        self.log('archive_budget',track=self.track,rounds=self.round,
                 sizes=[len(x) for x in anchors],transient=len(transient) if transient is not None else 0)

    def check_framing(self,check,projection):
        verdict = super().check_framing(check,projection)
        if self.t in self.captures:
            v = self.captures[self.t][1]
            v['raw_mask'] = np.asarray(self.boxes[0]['mask']).squeeze()>0
            if edge(v['mask']) or edge(v['raw_mask']):
                del self.captures[self.t]
                return dict(verdict,valid=False,measured_edge=True)
        return verdict

    def final_views(self,views,*,prefix=None):
        # Run after arrival, safety, station separation and actual exposure checks.
        p=self.plan_doc
        photos=self.exposures if prefix is None else prefix
        if prefix is not None:
            order=self.station_order
            k=len(photos)
            if (self.phase!='trip' or not 0<k<len(p.groups) or len(order)!=len(p.groups)
                    or set(order)!=set(p.representatives) or tuple(self.queue)!=order[k-1:]
                    or tuple(v['station'] for v in photos)!=order[:k] or photos[-1]['t']!=self.t
                    or (p.uid,p.track_id,p.target,p.round_id)!=(self.uid,self.track,self.target,self.round)
                    or any(s['plan_key']!=p.key or not s['designated'] or not s['valid'] for s in photos)):
                return 'invalid_active_prefix'
        elif len(photos)!=len(p.groups):
            return 'insufficient_views'
        ref=None
        if len(photos)==1:
            s=photos[0]
            if prefix is None and (p.groups!=('ABC',) or len(p.representatives)!=1 or
                    (p.uid,p.track_id,p.target,p.round_id)!=(self.uid,self.track,self.target,self.round) or
                    getattr(self,'single_plan',None)!=(self.track,self.round,p.t0,p.representatives)
                    or s['station']!=p.representatives[0] or s['t']!=self.t):
                return 'unplanned_single'
            a=getattr(self,'trigger_geometry',None)
            if (a is None or a.track!=self.track or a.floor_id!=id(self.floor)
                    or a.t!=self.begin or not a.t<=p.t0 or a.t>=s['t']):
                return 'missing_trigger_geometry'
            ref=a.view
        for i,s in enumerate(photos):
            capture = self.captures.get(s['t'])
            if not capture or capture[0]!=s['rgb_sha256']:
                return 'unbound_surface'
            key = 'ABC'[i]
            views[key]=capture[1]
        why,details = surface_check(self.g,self.points,views,single_reference=ref)
        self.log('surface_certificate',reason=why,details=details,
                 order=[v['station'] for v in photos])
        if why:
            return why
        for k,s in zip(views,photos):
            # An observed mask box, never a clipped extrapolation of an OBB.
            s.update(revalidated=True,bbox=details[k]['box'])
        return None


def install(dst):
    from ch4_birth import install as birth
    birth(dst,controller_type=Controller)
