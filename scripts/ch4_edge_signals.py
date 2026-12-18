"""Boundary-only review diagnostics. Visible cues and offline checks are separate."""
import math
from functools import lru_cache
import numpy as np

SIDES=('left','right','top','bottom')


def box_edges(box):
    x,y,r,b=box
    return [s for s,m in zip(SIDES,(x,640-r,y,480-b)) if m<=1]


def rims(a):
    return (a[:,0],a[:,-1],a[0,:],a[-1,:])


def inner_bands(mask, width=3):
    return (mask[:,:width].any(1),mask[:,-width:].any(1),
            mask[:width,:].any(0),mask[-width:,:].any(0))


def longest_run(array):
    p=np.flatnonzero(np.diff(np.r_[0,array,0].astype(np.int8)))
    return int(max(p[1::2]-p[::2],default=0))


def online(box,mask,valid):
    edges=box_edges(box)
    spans={s:longest_run(a) for s,a in zip(SIDES,rims(mask))}
    measured={s:longest_run(a) for s,a in zip(SIDES,rims(valid))}
    x,y,r,b=map(int,box)
    blocks=[valid[y:b,:2].all(1),valid[y:b,-2:].all(1),
            valid[:2,x:r].all(0),valid[-2:,x:r].all(0)]
    solid={s:longest_run(a) for s,a in zip(SIDES,blocks)}
    # One discrete yaw and/or pitch. No semantic label or post-action data.
    def direction(first,second,act1,act2):
        u,v=(s in edges for s in (first,second))
        if u and v:
            if measured[first]==measured[second]:return None
            return act1 if measured[first]>measured[second] else act2
        return act1 if u else act2 if v else None
    moves=[direction('left','right',2,3),direction('top','bottom',4,5)]
    return dict(edges=edges,runs=spans,valid_runs=measured,solid=solid,
                actions=[a for a in moves if a],backed=any(solid[s]>=3 for s in edges))


def linked_labels(native,wide,sid,valid,edges):
    # Same focal length and optical centre. Central crop checked by the caller.
    h,w=native.shape
    a,b=(wide.shape[0]-h)//2,(wide.shape[1]-w)//2
    inside=wide[a:a+h,b:b+w]
    outside=(wide[a:a+h,b-1],wide[a:a+h,b+w],wide[a-1,b:b+w],wide[a+h,b:b+w])
    res={}
    for side,x,y,z,support in zip(SIDES,rims(native),rims(inside),outside,inner_bands(valid & (native==sid))):
        cross=(x==sid)&(y==sid)&(z==sid)
        res[side]=dict(pairs=int(cross.sum()),longest=longest_run(cross),
                       supported=longest_run(cross & support))
    return dict(sides=res,margin_pixels=int((wide==sid).sum()-(inside==sid).sum()),
                linked_any=any(row['longest']>=3 for row in res.values()),
                linked_box=any(res[s]['supported']>=3 for s in edges),
                best_run=max((res[s]['supported'] for s in edges),default=0))


@lru_cache(maxsize=1)
def pixel_solid_angles():
    # Solid angle of a rectangular pixel on a pinhole camera, in steradians.
    f=320/math.tan(math.radians(79/2))
    x=(np.arange(641)-320)/f
    y=((np.arange(481)-240)/f)[:,None]
    area=np.arctan2(x*y,np.sqrt(1+x*x+y*y))
    return np.diff(np.diff(area,axis=0),axis=1)


def pose_quality(array,sid):
    fg=array==sid
    return dict(px=int(fg.sum()),sr=float(pixel_solid_angles()[fg].sum()),
                touch=bool(any(a.any() for a in rims(fg))))


def dimensions():
    return 960,1280,math.degrees(2*math.atan(2*math.tan(math.radians(79/2))))
