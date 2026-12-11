"""Select a short physical relay action from a masked, right-censored RGB-D view."""
from math import atan,cos,radians,sin,tan,degrees
import numpy as np

FOCAL=320/tan(radians(79)/2)
PRICE_GRID=(0.,.005,.01,.015,.02,.03,.04,.06,.08,.1,.2,1.)
INVERSE_DEPTH=5/((np.arange(32,dtype=float)+.5)/32)


def nominal(commands):
    yaw=x=z=0.
    for op in commands:
        if op==1:
            x+=.25*sin(yaw);z+=.25*cos(yaw)
        elif op in (2,3):
            yaw+=radians(30 if op==3 else -30)
        else:raise ValueError("Unknown Habitat action")
    return yaw,x,z


def source_plans(mask):
    yy,xx=np.nonzero(mask)
    bearing=degrees(atan((np.median(xx)-320)/FOCAL)) if len(xx) else 0.
    q=int(np.rint(bearing/30))
    turn=[3 if q>0 else 2]*abs(q)
    plans={"stay":[],"forward":[1],"straight2":[1,1],"straight4":[1]*4}
    for n in (1,2,4):plans["relay"+str(n)]=turn+[1]*n
    return plans


def measured_obstacles(d):
    yy,xx=np.mgrid[:480:8,:640:8]
    depth=d[::8,::8]*4.5+.5
    valid=(d[::8,::8]>0)&(d[::8,::8]<1)
    height=.88-(yy-240)*depth/FOCAL
    use=valid&(height>.15)&(height<.88)
    return np.column_stack([((xx-320)*depth/FOCAL)[use],depth[use]])


def clear_motion(obstacles,commands):
    if not len(obstacles):return True
    _,x,z=nominal(commands)
    vec=np.array([x,z]);length=np.linalg.norm(vec)
    if not length:return True
    abscissa=obstacles@(vec/length)
    cross=obstacles-np.clip(abscissa,0,length)[:,None]*(vec/length)
    return np.count_nonzero((np.linalg.norm(cross,axis=1)<.18)&(abscissa>.0))<3


def ray_scores(depth_norm,mask):
    from scipy.ndimage import minimum_filter
    d=np.asarray(depth_norm).squeeze();mask=np.asarray(mask,dtype=bool)
    if d.shape!=(480,640) or mask.shape!=d.shape or not np.isfinite(d).all() or d.min()<0 or d.max()>1:
        raise ValueError("Expected a normalized native depth image at 640x480")
    allplans=source_plans(mask)
    # Deduplicate physical commands, preferring the short control names.
    plans={}
    for k,v in allplans.items():
        if v not in plans.values():plans[k]=v
    inner=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
    yy,xx=np.where(inner)
    model_scores={"censored":{},"point":{}}
    if not len(xx):
        return dict(usable=False,inner=0,censored=0,plans=plans,clear={"stay":True},scores=model_scores)
    i=np.linspace(0,len(xx)-1,min(256,len(xx)),dtype=int)
    yy,xx=yy[i],xx[i]
    vals=d[yy,xx];clipped=vals==1;valid=vals>0
    obstacles=measured_obstacles(d);safe={k:clear_motion(obstacles,v) for k,v in plans.items()}
    for model,tail in (("censored",INVERSE_DEPTH),("point",np.array([5.]))):
        z=np.where(clipped[:,None],tail[None,:],(vals*4.5+.5)[:,None])
        x=(xx[:,None]-320)/FOCAL*z
        y=(yy[:,None]-240)/FOCAL*z
        for k,v in plans.items():
            yaw,tx,tz=nominal(v)
            rx=(x-tx)*cos(yaw)-(z-tz)*sin(yaw)
            rz=(x-tx)*sin(yaw)+(z-tz)*cos(yaw)
            with np.errstate(divide="ignore",invalid="ignore"):
                px=320+FOCAL*rx/rz
                py=240+FOCAL*y/rz
            measurable=valid[:,None]&(rz>.5)&(rz<=4.75)&(px>=0)&(px<640)&(py>=0)&(py<480)
            model_scores[model][k]=float(measurable.mean())
    return dict(usable=True,inner=int(inner.sum()),censored=int((inner&(d==1)).sum()),
                plans=plans,clear=safe,scores=model_scores)


def select(row,price,model="censored"):
    if not row["usable"]:return "stay"
    scores=row["scores"][model]
    return min((k for k in row["plans"] if row["clear"][k]),
               key=lambda k:(-round(scores[k]-price*len(row["plans"][k]),12), len(row["plans"][k]),k))


def fit_price(rows):
    if not rows:raise ValueError("No weak source input for calibration")
    curve=[]
    for price in PRICE_GRID:
        actions=sum(len(r["plans"][select(r,price)]) for r in rows)
        curve.append(dict(price=price,actions=actions,weak=len(rows)))
    chosen=next(e["price"] for e in curve if e["actions"]<=len(rows))
    return chosen,curve
