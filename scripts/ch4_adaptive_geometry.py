"""Prospective t262 object geometry. No historical object cloud or semantic label input."""
from pathlib import Path
import math,json
import numpy as np

SAM_SHA="6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"

def initialize(root):
    m=json.loads((root/'measurement.json').read_bytes())
    p=json.loads((root/'geometry.json').read_bytes())
    lo,hi=np.array(m['robust_bounds_along_tangent_front_up'])
    e,n=np.array(p['tangent']),np.array(p['front'])
    F,X,z=m['visible_center_FLU']
    if 'bottom_z_m' in p:
        if p['status']!='ok':raise ValueError('unsupported prior')
        return dict(size=p['size'],center=np.asarray(p['center']),tangent=e,front=n,
                    front_yaw_deg=p['front_yaw_deg'],bottom_z_m=p['bottom_z_m'],
                    initial_edge=p['initial_edge'],anchor=float((lo[0]+hi[0])/2),
                    near=float(hi[1]),seat=z,observed_span=float(hi[0]-lo[0]),prior=p,
                    height=m['height'],focal=m['focal_px'],coordinates=p['coordinates'])
    # Use crop in the camera, then the derivative of image x along the measured axis.
    du=m['focal_px']*(X*e[0]-F*e[1])/F**2
    l,r=m['box_xyxy'][::2]
    if abs(du)<1e-3 or (l<1)==(r>=m['image_shape'][0]-1):
        raise ValueError("requires one-sided horizontal crop with non-degenerate projection")
    missing_low=(l<1)==(du>0)
    L,D,H=p['size']
    a=hi[0]-L/2 if missing_low else lo[0]+L/2
    center=a*e+(hi[1]-D/2)*n
    return dict(size=[L,D,H],center=center,tangent=e,front=n,front_yaw_deg=p['front_yaw_deg'],
                initial_edge='low' if missing_low else 'high',du=du,
                anchor=float((lo[0]+hi[0])/2),seat=z,near=float(hi[1]),
                observed_span=float(hi[0]-lo[0]),prior=p,height=m['height'],focal=m['focal_px'],
                coordinates="t262 FL m, positive yaw left, z from floor")

def strip_sample(g,world,depth,roi):
    idx=np.s_[::4,::4]
    p=world[idx]
    z=depth[idx]
    a=p[:,:,:2]@g['tangent']
    b=p[:,:,:2]@g['front']
    keep=(z>=.5)&(z<5.)&(abs(p[:,:,2]-g['seat'])<=.05)
    keep&=(b>=g['near']-.8*g['size'][1])&(b<=g['near']+.12)
    keep&=np.isfinite(a)&(abs(a)<10)
    bins=np.full(z.shape,-999,dtype=np.int16)
    bins[keep]=np.floor(a[keep]*10).astype(int)
    valid=keep&roi[idx]
    return np.bincount(100+bins[valid],minlength=201),bins,valid

def estimate(g,hist):
    i=j=100+math.floor(10*g['anchor'])
    if hist[i]<10:return g,dict(update=False,reason='empty_seed')
    while i>0 and hist[i-1]>=10:i-=1
    while j<200 and hist[j+1]>=10:j+=1
    span=[(i-100)/10,(j-99)/10]
    size=span[1]-span[0]
    low,L,high=g['prior']['intervals'][0]
    record=dict(span=span,extent=size,counts=hist[i:j+1])
    if size<g['observed_span'] or size>1.25*high:
        return g,dict(record,update=False,reason='ambiguous_span')
    # Same width and height prior, floor alignment, yaw and front edge across arms.
    D,H=g['size'][1:]
    sigma=(high-low)/2
    fused=max(size,(size/.1**2+L/sigma**2)/(1/.1**2+1/sigma**2))
    c=np.mean(span)*g['tangent']+(g['near']-.5*D)*g['front']
    return dict(g,center=c,size=[fused,D,H],span=span),dict(record,update=True)

def projected_mask_seed(surface,t,R,depth,f):
    q=(surface-t)@R
    z=-q[:,2]
    u=np.floor(f*q[:,0]/np.maximum(z,.01)+320).astype(int)
    v=np.floor(240-f*q[:,1]/np.maximum(z,.01)).astype(int)
    ok=(z>=.5)&(z<=5.)&(u>=0)&(u<640)&(v>=0)&(v<480)
    ok[ok]=abs(depth[v[ok],u[ok]]-z[ok])<=.08
    return np.unique(np.column_stack((u[ok],v[ok])),axis=0)


def component_check(mask,seed):
    """Check only the component supported by the original track. Do not erode its boundaries."""
    from scipy.ndimage import label
    labels,_=label(mask,np.ones((3,3),int))
    support=np.bincount(labels[seed[:,1],seed[:,0]],minlength=2)
    which=1+int(np.argmax(support[1:]))
    v,u=np.where(labels==which)
    if not len(u):return dict(ok=False,reason='empty')
    margin=int(min(u.min(),v.min(),labels.shape[1]-1-u.max(),labels.shape[0]-1-v.max()))
    recall=float(support[which]/max(1,len(seed)))
    return dict(ok=bool(recall>=.60 and margin>0),margin=margin,recall=recall,
                bbox=[int(u.min()),int(v.min()),int(u.max()+1),int(v.max()+1)])

def mask_gate(predictor,rgb,uv,box):
    import cv2
    import torch
    seed=np.zeros(rgb.shape[:2],np.uint8)
    if len(uv)<20:return seed>0,dict(reason='insufficient_seed')
    seed[uv[:,1],uv[:,0]]=1
    core=cv2.distanceTransform(cv2.morphologyEx(seed,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)),cv2.DIST_L2,5)
    score=core[uv[:,1],uv[:,0]]
    pts=[uv[np.argmax(score)]]
    for _ in range(3):
        radius=np.min(np.linalg.norm(uv[:,None]-np.array(pts)[None],axis=2),axis=1)
        pts.append(uv[np.argmax(radius*np.minimum(score,6))])
    with torch.inference_mode():
        predictor.set_image(np.ascontiguousarray(rgb),image_format='RGB')
        masks,q,_=predictor.predict(point_coords=np.array(pts,np.float32),
             point_labels=np.ones(len(pts),np.int32),box=np.array(box,np.float32),multimask_output=True)
    recall=masks[:,uv[:,1],uv[:,0]].mean(axis=1)
    k=int(np.argmax(recall+np.clip(q,0.,1.)))
    good=bool(recall[k]>=.60 and q[k]>=.5)
    return (masks[k] if good else seed>0),dict(seed=len(uv),points=np.array(pts),quality=q,recall=recall,
                  selected=k,passed=good,mask_area=int(masks[k].sum()))
