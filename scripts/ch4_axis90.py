"""Simple first geometric sector, then update the sector with associated post-trigger RGB.
The orientation of the planning window is distinct from the measured cuboid axes.
"""
import math
from itertools import permutations
import numpy as np
from ch4_view_route import turn
from ch4_sector_review import reference_angles


def clip(arcs,left,right):
    return [(max(left,a),min(right,b)) for a,b in arcs if max(left,a)<=min(right,b)]


def length(arcs):
    return sum(b-a for a,b in arcs)


def select_window(g,arcs,angles,xy,start,semantic=None,frozen=None):
    """Angles and intervals unwrapped in geometric frame. World headings are degrees.
    A hole can displace the actual station, not a nominal reference. Never fill a hole.
    """
    base=float(g['front_yaw_deg'])
    angles=np.asarray(angles)
    distance=np.linalg.norm(np.asarray(xy)-np.asarray(start),axis=1)
    lo,hi=arcs[0][0],arcs[-1][1]
    middle=(lo+hi)/2
    hypotheses=[turn(base),turn(base+180)]
    detail=dict(geometric=hypotheses,semantic=semantic,total_deg=length(arcs),trials=[])
    if length(arcs)<90-1e-8 and frozen is None:
        refs=reference_angles(arcs)
        detail.update(mode='narrow',selected=None,center=turn(base+refs[1]),refs=list(refs),arcs=arcs)
        return arcs,refs,detail
    faces=hypotheses if semantic is None else [semantic]
    if frozen is not None: faces=[frozen]
    options=[]
    for face in faces:
        # Use the equivalent angle nearest the feasible union. A window may cross the seam.
        phi=middle+turn(face-base-middle)
        coverage=length(clip(arcs,phi-45,phi+45))
        # Center when both sides extend far enough; else start at the limiting edge.
        mid=phi if frozen is not None else min(max(phi,lo+45),hi-45)
        refs=(mid-45,mid,mid+45)
        window=clip(arcs,refs[0],refs[2])
        keep=(angles>=refs[0]-1e-10)&(angles<=refs[2]+1e-10)
        counts=int(keep.sum())
        detail['trials'].append(dict(face=face,nominal_deg=coverage,window_deg=length(window),
                                     shift=mid-phi,stations=counts))
        if not counts or not window:continue
        rank=(-round(coverage,8),abs(mid-phi),-length(window),float(distance[keep].min()),turn(face))
        options.append((rank,window,refs,face))
    if not options:return [],None,detail
    _,window,refs,face=min(options,key=lambda x:x[0])
    mode='repair' if frozen is not None else ('geometry' if semantic is None else 'semantic')
    detail.update(mode=mode,selected=face,center=turn(base+refs[1]),refs=list(refs),arcs=window)
    return window,refs,detail


class Heading:
    """First new bearing is tentative. Correlated views cannot cast separate votes."""
    def __init__(self,trigger):
        self.trigger=trigger
        self.records=[]
        self.yaw=None
        self.seen=[]

    def fresh(self,xy,yaw,pitch):
        """An already-seen camera pose is not a new view after returning from a turn."""
        if any(math.dist(p,xy)<.05 and abs(turn(yaw-y))<1 and abs(pitch-t)<1
               for p,y,t in self.seen):
            return False
        self.seen.append((tuple(xy),yaw,pitch))
        return True

    def add(self,t,xy,yaw,quality):
        if t<=self.trigger or yaw is None or not math.isfinite(yaw) or not quality>0:
            return False
        new=(tuple(xy),turn(yaw),quality)
        # Keep only the strongest image taken at a given position, and at most 2 positions.
        if any(math.dist(xy,p)<.25-1e-5 and q>=quality for p,a,q in self.records):
            return False
        self.records=([r for r in self.records if math.dist(xy,r[0])>=.25-1e-5]+[new])[-2:]
        if len(self.records)>1 and abs(turn(self.records[0][1]-yaw))>90:
            return False
        self.yaw=turn(math.degrees(math.atan2(
            sum(q*math.sin(math.radians(a)) for p,a,q in self.records),
            sum(q*math.cos(math.radians(a)) for p,a,q in self.records))))
        return True


def change(old,new,old_shots,new_shots):
    """Compare actual camera commands, invariant to slot renaming."""
    if len(old.representatives)!=len(new.representatives):return True
    def close(a,b):
        p=old.goals['ABC'.index(a)].xy
        q=new.goals['ABC'.index(b)].xy
        x,y=old_shots[a],new_shots[b]
        return (math.dist(p,q)<.25-1e-9 and x and y and
                abs(turn(x['yaw']-y['yaw']))<15 and abs(x['pitch']-y['pitch'])<15)
    return not any(all(close(a,b) for a,b in zip(old.representatives,order))
                   for order in permutations(new.representatives))
