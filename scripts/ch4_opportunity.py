"""Online re-acquisition utility. Only observed depth, hypotheses, poses and known free rays."""
import math
import numpy as np
from ch4_retry_turn import cost
import ch4_trip_geometry as tg

# At most one candidate per distinct search objective, plus the incumbent.
ROUTE_TRIALS = 4
STEP = .25


def sample_surface(points):
    """Voxel-balanced support. Never substitute the bounding box for the instance."""
    p = np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
        return None
    cells, ids = np.unique(np.floor(p/.05).astype(int),axis=0,return_index=True)
    if len(ids)<2:
        return None
    return p[ids[np.linspace(0,len(ids)-1,min(len(ids),128),dtype=int)]]


def weights(p, frame, f):
    """Separate measured external depth from missing depth and from matching surface."""
    pos,axes,depth = frame
    q=(p-np.asarray(pos))@axes
    z=q[:,2]
    x=np.floor(320+f*q[:,0]/np.maximum(.01,z)).astype(int)
    y=np.floor(240+f*q[:,1]/np.maximum(.01,z)).astype(int)
    ok=(x>=0)&(x<640)&(y>=0)&(y<480)&(z>=.5)&(z<5)
    depth=depth[y.clip(0,479),x.clip(0,639)]
    measured=ok&(depth>=.5)&(depth<5.)
    return dict(supported=measured&(np.abs(z-depth)<=.08),
                occluded=measured&(depth<z-.08),outside=~ok)


def outside(g,points,xy,yaw,pitch):
    u,v,z=tg.project(points,g,xy,yaw,pitch)
    return (u<0)|(u>=640)|(v<0)|(v>=480)|(z<.5)|(z>=5.)


def scale(box):
    a,b,c,d=box
    return math.sqrt(max(0,c-a)*max(0,d-b))


def gain(g,p,vol,history,xy,shot):
    """Estimate a repair of observed deficits, conditional on a measured surface.

    The estimated silhouette contributes framing headroom, never evidence of
    known free space. Unknown rays cannot count as recovered support.
    """
    cam=np.r_[xy,g['height']]
    hit,unknown=vol.trace(np.broadcast_to(cam,p.shape),p-cam,g)
    inside=~outside(g,p,xy,shot['yaw'],shot['pitch'])
    clear=inside & ~(hit|unknown)
    past=history[-1]
    seen=np.logical_or.reduce([a['supported'] for a in history])
    need=(past['occluded']|past['outside'])&~seen
    relief=float((need&clear).sum()/max(1,need.sum()))
    recurrent=float((clear&seen).sum()/max(1,seen.sum()))
    # The last camera may hide a portion seen in another view. Reward its
    # recovery even though it cannot count as newly seen geometry twice.
    hidden=past['occluded']|past['outside']
    restore=float((hidden&clear).sum()/max(1,hidden.sum()))
    u,v,z=tg.project(tg.corners(g),g,xy,shot['yaw'],shot['pitch'])
    margins=np.array([min(u)/640,min(v)/480,1-max(u)/640,1-max(v)/480])
    border=np.asarray(past['sides'],bool)
    frame=0.
    if border.any():
        # Only the actually clipped directions earn a framing bonus.
        frame=float(np.clip(margins[border].min()/.05,0.,1.))
    width=scale(shot['bbox'])
    largest=max(a['width'] for a in history)
    detail=max(0,1-largest/max(1,width)) if largest>0 else 0.
    # Orthogonal camera displacement in units of one translation. A radial
    # shuffle receives no lateral credit, neither does an already tried bearing.
    vec=np.asarray(xy)-g['center']
    def shift(e):
        old=np.asarray(e['xy'])-g['center']
        return abs(vec[0]*old[1]-vec[1]*old[0])/max(.01,math.hypot(*old))
    lateral=min(1.,min(map(shift,history))/STEP)
    clarity=float(clear.mean())
    # Missing regions take priority. Independent rays still matter when a
    # geometrically complete fragment has failed to elicit a detection.
    complement=max(relief,restore,frame,detail)
    aspect=lateral*recurrent
    value=clarity*(complement+(1-complement)*aspect)
    return dict(gain=float(value),clear=clarity,unknown=float(unknown.mean()),
                blocked=float(hit.mean()),relief=relief,restore=restore,margin=frame,
                detail=detail,lateral=lateral,retained=recurrent)


def priced(evidence,obs,bends,shot,remaining,distance):
    actions=cost(obs,bends,shot)
    reserve=1+math.ceil(distance/STEP)
    horizon=remaining-reserve
    net=evidence['gain']-actions['planned']/max(1,horizon)
    return dict(**actions,**evidence,reserve=reserve,remaining=remaining,
                affordable=actions['planned']<=horizon,utility=net)


def select(options, history, sole, protected, complete):
    """Replace a station independently from deferring the current visit.

    No early exit from a single miss or a truncated shortlist. Ties keep
    the incumbent. 'Complete' also requires every tested route to resolve.
    """
    if protected or not options or not options[0]:
        return 'keep',0
    valid=[i for i,q in enumerate(options) if q and q['affordable']]
    best=max(valid,key=lambda i:options[i]['utility']) if valid else 0
    if valid and options[best]['utility']>0:
        return ('replace' if best else 'keep'),best
    certified=(len(history)>=2 and all(x['miss'] for x in history[-2:])
               and math.dist(history[-1]['xy'],history[-2]['xy'])>=STEP-1e-6)
    if (sole and certified and complete and all(options)
            and all(q['unknown']==0 for q in options)):
        return 'defer',None
    # A low absolute utility is not a reason to withdraw this instance.
    # Allow a cheaper Pareto improvement without spending another attempt.
    first=options[0]
    better=[i for i in valid if options[i]['gain']>=first['gain']
            and options[i]['planned']<first['planned']]
    if better:
        return 'replace',max(better,key=lambda i:options[i]['utility'])
    return 'keep',0
