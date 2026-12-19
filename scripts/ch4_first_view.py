"""Diagnostic first-view selector, FLU metres. No simulator or ground truth imports."""
import math
from collections import deque
import numpy as np
import ch4_view_route as route
import ch4_local_sector as room
from ch4_trip_geometry import unit

G = room.G
BUDGET = 16
STRIDE = 12
# Nuisance samples (seat height fraction, back thickness fraction) for a seat-like
# object. They are deliberately coarse priors, not shape measurements.
PROFILES = ((.4,.15),(.5,.2),(.6,.25))


def reachable(grid, start, yaw, budget):
    """Bounded BFS, one representative per 5 cm/yaw state. Actual XY stays unsnapped."""
    q=deque([(np.asarray(start,float),int(round(yaw/30))%12,())])
    seen=set()
    while q:
        xy,h,actions=q.popleft()
        key=route.cell(xy),h
        if key in seen: continue
        seen.add(key)
        yield xy,h,actions
        if len(actions)>=budget: continue
        nxt=xy+.25*unit(h*30)
        if route.clear(grid,xy,nxt):
            q.append((nxt,h,actions+(1,)))
        q.append((xy,(h+1)%12,actions+(2,)))
        q.append((xy,(h-1)%12,actions+(3,)))


def poses(grid,g,vol,start,yaw0,allowed,budget=BUDGET):
    """Intersect lattice endpoints with observed room & standing cells, including turns."""
    region=set(map(tuple,np.rint(allowed/G).astype(int)))
    # Choose a single feasible orientation per endpoint with the same camera as the planner.
    opts={}
    for xy,h,actions in reachable(grid,start,yaw0,budget):
        if route.cell(xy) not in region or not (.5<math.dist(xy,g['center'])<=room.LIMIT):continue
        opts.setdefault(tuple(np.round(xy,6)),[]).append((h,actions))
    if not opts:return []
    points=np.asarray(list(opts))
    fit,ys,ps,margin=room._framing(g,points)
    support,proxy=vol.support(g)
    if not support or proxy:return []
    result=[]
    for idx in range(0,len(points),192):
        ids=np.flatnonzero(fit[idx:idx+192])+idx
        if not len(ids):continue
        codes=vol.visibility(g,points[ids],ys[ids],ps[ids],support)
        for i in ids[codes==0]:
            tilt=int(round(ps[i]/30))
            choices=[]
            for h,path in opts[tuple(points[i])]:
                turns=int(round(route.turn(ys[i]-h*30)/30))
                actions=path+(2 if turns>0 else 3,)*abs(turns)+(4 if tilt>0 else 5,)*abs(tilt)
                if 0<len(actions)<=budget:
                    choices.append(actions)
            if choices:
                best=min(choices,key=lambda a:(len(a),a.count(1),a))
                result.append(dict(xy=points[i].tolist(),yaw=float(ys[i]),pitch=float(ps[i]),
                                   margin=float(margin[i]),actions=list(best)))
    return result


def anchors(view, focal, vec):
    """One real surface anchor per image cell, nearest sample wins."""
    y,p=np.radians([view['yaw'],view['pitch']])
    c,s=np.cos(y),np.sin(y)
    cp,sp=np.cos(p),np.sin(p)
    R=np.array([[s,sp*c,cp*c],[-c,sp*s,cp*s],[0,-cp,sp]])
    x,y,z=(vec@R).T
    u=320+focal*x/np.maximum(z,.001)
    v=240+focal*y/np.maximum(z,.001)
    ids=np.flatnonzero((z>=.5)&(z<=5)&(u>=0)&(u<640)&(v>=0)&(v<480))
    ids=ids[np.argsort(z[ids],kind='stable')]
    idx=np.unique(np.floor(np.c_[u[ids],v[ids]]/STRIDE),axis=0,return_index=True)[1]
    return ids[idx],z[ids[idx]]


def slab(origin,d,lo,hi):
    """First axial depth on rays hitting a cuboid, infinity for misses."""
    parallel=np.abs(d)<1.e-9
    a=(np.asarray(lo)-origin)/np.where(parallel,1,d)
    b=(np.asarray(hi)-origin)/np.where(parallel,1,d)
    enter=np.where(parallel,-np.inf,np.minimum(a,b)).max(1)
    leave=np.where(parallel, np.inf,np.maximum(a,b)).min(1)
    outside=(parallel&((origin<np.asarray(lo))|(origin>np.asarray(hi)))).any(1)
    return np.where(~outside & (enter>0) & (enter<=leave),enter,np.inf)


def compare(g,cam,d,profile):
    """Sign hypotheses share centre, size, axes, and one actual camera; no fictitious label gain."""
    l,w,h=np.asarray(g['size'])
    M=np.array([[*g['tangent'],0],[*g['front'],0],[0,0,1.]])
    o=M@(cam-np.r_[g['center'],g['bottom_z_m']])
    D=d@M.T
    def box(y0,y1,h0,h1):
        return slab(o,D,[-l/2,y0,h0],[l/2,y1,h1])
    if profile is None:
        z=box(-w/2,w/2,0,h)
        return z,z
    seat,back=profile
    base=box(-w/2,w/2,0,seat*h)
    return (np.minimum(base,box(-w/2,(-.5+back)*w,seat*h,h)),
            np.minimum(base,box((.5-back)*w,w/2,seat*h,h)))


def known_paths(vol,cam,delta):
    """No whole-box exemption. Unknown or unrelated earlier return cancels credit."""
    if not len(delta):return np.zeros(0,bool)
    hit,unknown=vol.trace(np.broadcast_to(cam,delta.shape),delta)
    return ~(hit|unknown)


def distinct(a,b):
    valid=(a>=.5)&(b>=.5)&(a<=5)&(b<=5)
    diff=np.zeros_like(a)
    np.subtract(a,b,out=diff,where=valid)
    return valid&(np.abs(diff)>2*G)


def evaluate(view,g,vol,history,points,profiles):
    cam=np.r_[view['xy'],g['height']]
    rays=points-cam
    idx,depth=anchors(view,g['focal'],rays)
    vec=rays[idx]
    d=vec/depth[:,None]
    # First test the common camera pixels. Require distinct predicted depths across
    # all nuisance samples and a consistent sign, never count silhouette-only pixels.
    pairs=[compare(g,cam,d,p) for p in profiles or (None,)]
    valid=np.logical_and.reduce([distinct(a,b) for a,b in pairs])
    valid&=np.logical_or(np.logical_and.reduce([a>b for a,b in pairs]),
                         np.logical_and.reduce([a<b for a,b in pairs]))
    # Only credit sightlines to measured anchors, not empty pixels in a completion.
    # The prototype depth difference labels potentially informative regions.
    # Neither synthetic return is a real depth measurement.
    # Fallback: angle-separated re-observation of already associated points with
    # clear measured sightlines. It does not claim visibility of unseen geometry.
    dist=np.linalg.norm(vec,axis=1)
    direct=vec/np.maximum(.001,dist[:,None])
    clear=known_paths(vol,cam,vec)
    comp=np.ones(len(idx))*2
    for pos in history:
        v=points[idx]-pos
        cosine=np.sum(v*direct,1)/np.maximum(.001,np.linalg.norm(v,axis=1))
        comp=np.minimum(comp,1-np.clip(cosine,-1,1))
    comp[comp<1e-10]=0.
    discriminating=int((valid&clear).sum())
    gain=float(np.sum(comp*clear)/max(len(points),1))
    novelty=float(np.sum(comp*clear*valid))
    # Both scores per action, using separate objectives rather than mixing units.
    cost=len(view['actions'])
    return dict(view,raw_gap=int(valid.sum()),clear_gap=discriminating,
                direct_support=int(clear.sum()),complement=gain,
                score=novelty/cost,complement_per_action=gain/cost)


def select(rows):
    if not rows:return None,'no_valid_pose'
    key=lambda r:(r['score'],r['complement_per_action'],r['margin'],-len(r['actions']))
    best=max(rows,key=key)
    if best['score']>0:return best,'test_opposite_fronts'
    if best['complement_per_action']>1.e-9:return best,'reobserve_measured_surface'
    return None,'no_supported_gain'


def plan(g,frames,start,yaw,history,target,budget=BUDGET):
    indices,trail=room._keys(frames,g['center'],g['height'])
    vol=room._Volume(g,start)
    for i in indices:vol.integrate(*frames[i])
    audit=dict(n_integrated=len(indices),budget=budget,stride=STRIDE)
    grid,allowed=vol.navigation(start,trail,audit)
    options=poses(grid,g,vol,start,yaw,allowed,budget)
    # Thin to one reached pose per 20 cm cell and yaw, with no snapping of actual position.
    unique={}
    for v in sorted(options,key=lambda v:(len(v['actions']),-v['margin'])):
        key=tuple(np.rint(np.array(v['xy'])/.20))+(v['yaw'],v['pitch'])
        unique.setdefault(key,v)
    p=np.asarray(g['surface'])
    p=p[np.unique(np.rint(p/G),axis=0,return_index=True)[1]]
    profiles=PROFILES if target in {'couch','sofa','chair'} else ()
    rows=[evaluate(v,g,vol,history,p,profiles) for v in unique.values()]
    chosen,why=select(rows)
    audit.update(n_endpoints=len(options),n_scored=len(rows),surface_cells=len(p),profiles=profiles,
                 n_positive=sum(v['clear_gap']>0 for v in rows),reason=why)
    return chosen,audit,rows
