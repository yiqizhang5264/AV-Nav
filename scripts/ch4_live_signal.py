"""Online edge-triggered object evidence in episode forward-left-up coordinates.

Only RGB, metric depth, camera poses and target-class detector candidates enter
this adapter. Geometry prompting and final identity review are independent.
"""
from collections import deque
from pathlib import Path
import json
import math
import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.spatial import cKDTree

from ch4_batch_scan import usable_pixel_box
from ch4_edge_signals import online, box_edges
from ch4_batch_prior import measure, prompt, save, FOCAL
from ch4_batch_input_repair import request
from ch4_advisory_size import envelope
import ch4_trip_geometry as tg

F = FOCAL
H = .88


def _coordinates(frame):
    c, axes, depth = frame
    return np.asarray(c,float), np.asarray(axes,float), np.asarray(depth).reshape(480,640)


def _points(frame, mask):
    c, axes, z = _coordinates(frame)
    v,u = np.where(mask)
    ray = np.stack([(u-319.5)/F,(v-239.5)/F,np.ones(len(v))],1)
    return c + (ray*z[v,u,None]) @ axes.T


def _surface(frame,box):
    """Keep the measured median-depth component of the target mask or its box."""
    _,_,z = _coordinates(frame)
    x,y,r,b = np.rint(box['box']).astype(int)
    if not usable_pixel_box((x,y,r,b)):
        return None
    mask = np.zeros_like(z,dtype=bool)
    mask[y:b,x:r]=True
    if box.get('mask') is not None:
        sam=np.asarray(box['mask']).squeeze()>0
        if sam.shape!=mask.shape:
            return None
        # SAM can reach the actual edge even if the rounded box misses by one pixel.
        mask=sam.copy()
        if not mask[y:b,x:r].any():
            return None
    valid=mask & np.isfinite(z) & (z>.5) & (z<5.)
    a=np.sort(z[valid])
    if len(a)<24:
        return None
    m=a[len(a)//2]
    group=next(g for g in np.split(a,np.flatnonzero(np.diff(a)>.10)+1) if g[0]<=m<=g[-1])
    valid &= (z>=group[0]) & (z<=group[-1])
    labels,_=label(valid,np.ones((3,3),int))
    count=np.bincount(labels[y:b,x:r].ravel())
    if len(count)<2:
        return None
    k=1+count[1:].argmax()
    valid &= labels==k
    if count[k]<24 or valid.sum()<len(a)*.5:
        return None
    return valid


def _reduced(points):
    _,idx=np.unique(np.rint(points/.015).astype(np.int32),axis=0,return_index=True)
    return points[idx]


def _bounded(g,points):
    """Do not assign nearby furniture to an instance just because it touches."""
    d=points[:,:2]-g['center']
    lo=g['bottom_z_m']
    lim=np.maximum(g['size'],np.asarray(g['prior']['intervals'])[:,2])
    use=(np.abs(d@g['tangent'])<=lim[0]/2+.12)&(np.abs(d@g['front'])<=lim[1]/2+.12)
    use &= (points[:,2]>=lo-.08)&(points[:,2]<=lo+lim[2]+.08)
    return points[use]


def _history_span(g,frames):
    """Geometric support for length only, never write unsegmented history to the object."""
    e,n=g['tangent'],g['front']
    anchor=g['anchor']
    limit=g['prior']['intervals'][0][2]*1.25
    hits={}
    v,u=np.mgrid[0:480:4,0:640:4]
    grid=np.stack([(u-319.5)/F,(v-239.5)/F,np.ones_like(u)],axis=-1)
    observed=set()
    for frame in reversed(frames):
        c,axes,z=_coordinates(frame)
        if abs(c[2]-g['height'])>.12 or np.linalg.norm(c[:2]-g['center'])>5.:
            continue
        identity=tuple(np.rint(np.r_[c/.10,axes[:,2]*10]).astype(int))
        if identity in observed:
            continue
        observed.add(identity)
        z=z[::4,::4]
        ok=(z>.5)&(z<5.)
        p=c+(grid[ok]*z[ok,None])@axes.T
        a=p[:,:2]@e-anchor
        b=p[:,:2]@n-g['near']
        strip=(abs(p[:,2]-g['seat'])<=.05)&(b>=-.8*g['size'][1])&(b<=.12)&(abs(a)<limit+.2)
        ids,counts=np.unique(np.floor(a[strip]*10).astype(int),return_counts=True)
        for i,k in zip(ids,counts):
            hits[int(i)]=hits.get(int(i),0)+int(k)
    stats=dict(history_views=len(observed),history_fused=False)
    if len(observed)<2 or hits.get(0,0)<10:
        return g,stats
    i=j=0
    while hits.get(i-1,0)>=10:i-=1
    while hits.get(j+1,0)>=10:j+=1
    span=[anchor+i/10,anchor+(j+1)/10]
    length=span[1]-span[0]
    stats['strip_extent_m']=float(length)
    if length<g['observed_span'] or length>limit:
        return g,stats
    low,mode,high=g['prior']['intervals'][0]
    sigma=.5*(high-low)
    fused=max(length,(length/.10**2+mode/sigma**2)/(1/.10**2+1/sigma**2))
    center=np.mean(span)*e+(g['near']-.5*g['size'][1])*n
    stats['history_fused']=True
    return dict(g,center=center,size=[fused,*g['size'][1:]],span=span),stats


def _geometry(m,prior,frame):
    c,axes,z=_coordinates(frame)
    # The measurement frame is camera-foot FLU. Only level cameras enter this conversion.
    R=np.column_stack((axes[:2,2],-axes[:2,0]))
    e,n=R@prior['tangent'],R@prior['front']
    lo,hi=np.asarray(m['robust_bounds_along_tangent_front_up'])
    return dict(center=c[:2]+R@prior['center'],tangent=e,front=n,
                front_yaw_deg=math.degrees(math.atan2(n[1],n[0])),size=prior['size'].tolist(),
                height=float(c[2]),bottom_z_m=float(c[2]-H+prior['bottom_z_m']),
                anchor=float((lo[0]+hi[0])/2+c[:2]@e),near=float(hi[1]+c[:2]@n),
                seat=float(c[2]-H+m['visible_center_FLU'][2]),focal=F,
                observed_span=float(hi[0]-lo[0]),initial_edge=prior['initial_edge'],
                coordinates='episode FLU m',prior=prior)


def _merge(g,points,new):
    p=_bounded(g,new)
    if len(p)<24:
        return g,points,dict(matched=False,updated=False,drift_m=0.,reason='insufficient_associated_points')
    fused=_reduced(np.vstack((points,p)))
    e,n=g['tangent'],g['front']
    a,b=fused[:,:2]@e,fused[:,:2]@n
    lo,hi=np.quantile(np.c_[a,b,fused[:,2]],[.005,.995],axis=0)
    extent=hi-lo
    upper=np.asarray(g['prior']['intervals'])[:,2]
    if np.any(extent>1.25*upper):
        return g,points,dict(matched=False,updated=False,drift_m=0.,reason='span_conflict')
    size=np.maximum(g['size'],extent)
    # Minimum translation of the estimated box needed to contain the accumulated support.
    old=np.array([g['center']@e,g['center']@n,g['bottom_z_m']+g['size'][2]*.5])
    newcenter=np.clip(old,hi-size*.5,lo+size*.5)
    center=newcenter[0]*e+newcenter[1]*n
    drift=float(np.linalg.norm(center-g['center']))
    result=dict(g,center=center,size=size.tolist(),bottom_z_m=float(newcenter[2]-.5*size[2]))
    return result,fused,dict(matched=True,updated=True,drift_m=drift,points=len(fused))


def update(g,points,frame,rgb,boxes):
    """Associate by reprojection, depth agreement and connected current instance support."""
    c,axes,z=_coordinates(frame)
    q=(points-c)@axes
    u=np.floor(320+F*q[:,0]/np.maximum(q[:,2],.01)).astype(int)
    v=np.floor(240+F*q[:,1]/np.maximum(q[:,2],.01)).astype(int)
    ok=(q[:,2]>.5)&(q[:,2]<5.)&(u>=0)&(u<640)&(v>=0)&(v<480)
    ok[ok]=abs(z[v[ok],u[ok]]-q[ok,2])<=.08
    u,v=u[ok],v[ok]
    stats=dict(matched=False,updated=False,drift_m=0.,n_projected=int(len(u)))
    if len(u)<6:return g,points,dict(stats,reason='no_visible_seeds')
    matches=[]
    for index,box in enumerate(boxes):
        if box.get('mask') is None:continue
        mask=_surface(frame,box)
        if mask is None:continue
        ratio=float(mask[v,u].mean())
        if ratio>=.60:matches.append((ratio,mask,index))
    if not matches:return g,points,dict(stats,reason='no_consistent_mask')
    ratio,mask,index=max(matches,key=lambda x:x[0])
    new,p,r=_merge(g,points,_points(frame,mask))
    yy,xx=np.where(mask)
    return new,p,dict(r,index=index,recall=ratio,n_projected=len(u),bbox=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)])


class LiveSignal:
    """One instance per episode. Call on every normal observation, including empty box lists."""
    update=staticmethod(update)
    interior_cue = None  # opt-in alternative source of geometric proposals
    object_memory = None
    origin_z = 0.

    def __init__(self,target,port,output):
        self.target=target
        self.port=port
        self.root=Path(output)/'signal'
        self.root.mkdir(exist_ok=True,parents=True)
        self.rgb=deque(maxlen=2)
        self.bank=deque(maxlen=48)
        self.tried=[]
        self.turns=[]

    def _size(self,m,mask,rgb,context,folder):
        folder.mkdir(exist_ok=False)
        save(folder/'measurement.json',m)
        im=rgb.copy()
        outer=np.pad(mask,1)
        inner=np.logical_and.reduce([outer[j:j+480,i:i+640] for j,i in ((0,1),(2,1),(1,0),(1,2))])
        im[mask&~inner]=[255,0,255]
        paths=[folder/k for k in ('history.png','current.png','annotation.png')]
        for a,p in zip((context,rgb,im),paths):
            Image.fromarray(a).save(p)
        reply=request(self.port,paths,prompt(m))
        save(folder/'prior.json',reply)
        choice=reply['raw']['choices'][0]
        if choice['finish_reason']!='stop':raise ValueError('incomplete geometry prior')
        prior=envelope(m,json.loads(choice['message']['content']))
        if prior.get('status')!='ok':raise ValueError(prior.get('status'))
        return prior

    def propose(self,frames,rgb,boxes,t):
        frame=frames[-1]
        c,axes,z=_coordinates(frame)
        yaw=math.degrees(math.atan2(axes[1,2],axes[0,2]))
        rgb=np.ascontiguousarray(rgb[:,:,:3],dtype='uint8')
        context=self.rgb[0] if self.rgb else rgb
        self.rgb.append(rgb.copy())
        details=[]
        report=dict(t=int(t),status='no_edge',candidates=details)
        choices=[]
        previous=list(self.bank)
        for k,box in enumerate(boxes):
            xyxy=np.rint(box['box']).astype(int).tolist()
            row=dict(index=k,box=xyxy,score=float(box['score']),sam=box.get('mask') is not None)
            details.append(row)
            if not usable_pixel_box(xyxy):
                row['reason']='invalid_box'
                continue
            edges=box_edges(xyxy)
            mask=_surface(frame,box)
            if mask is None:
                row['reason']='insufficient_depth'
                continue
            p=_reduced(_points(frame,mask))
            if row['sam'] and len(p)>=6:
                self.bank.append((int(t),k,p))
            if not edges:
                cue = self.interior_cue(row,mask,z) if self.interior_cue else None
                if cue is None:
                    row['reason']='interior'
                    continue
            else:
                cue=online(xyxy,mask,mask)
            row.update(cue=cue,valid_depth=int(mask.sum()))
            if not cue['backed']:
                row['reason']='unsupported_boundary'
                continue
            if abs(axes[2,2])>.001:
                row['reason']='nonlevel_camera'
                continue
            if self.object_memory is not None and row['sam']:
                match=self.object_memory.lookup(self.target,(c,axes,z),mask,p,self.origin_z,F,t)
                row['object_match']=match
                if match['blocked']:
                    row['reason']=match['blocked']
                    continue
            center=np.median(p,axis=0)
            if any(np.linalg.norm(c-q)<.25 and np.linalg.norm(center-a)<.25 and
                   abs((yaw-b+180)%360-180)<1 for q,a,b in self.tried):
                row['reason']='same_observation'
                continue
            choices.append((k,row,mask,p,center))
        if not choices:
            return None,None,report
        for idx,row,mask,p,centroid in sorted(choices,key=lambda o:('occlusion' in o[1]['cue'],-o[1]['score'])):
            m=measure(dict(target=self.target,box_xyxy=row['box'],score=row['score']),z,mask)
            if m['status']!='measured':
                row['reason']=m['status']
                continue
            self.tried.append((c.copy(),centroid,yaw))
            folder=self.root/f't{t:04d}_box{idx:02d}'
            try:
                prior=self._size(m,mask,rgb,context,folder)
            except Exception as e:
                row.update(reason='prior_failed',error=str(e)[:260])
                report['status']='prior_failed'
                continue
            g=_geometry(m,prior,frame)
            g,hist=_history_span(g,frames)
            if 'occlusion' in row['cue']:
                g['occlusion']=row['cue']['occlusion']
            # Depth strips may refine geometry; only verified masks are instance points.
            full=_points(frame,mask)
            points=_bounded(g,full)
            if len(points)<24 or len(points)<.75*len(full):
                row.update(reason='insufficient_instance_geometry',n_points=len(points))
                report['status']='insufficient_instance_geometry'
                continue
            points=_reduced(points)
            support=[]
            if len(points)>=6:
                tree=cKDTree(points)
                for old_t,old_k,old in previous:
                    d=tree.query(old,distance_upper_bound=.08)[0]
                    if np.isfinite(d).sum()<6:continue
                    back=cKDTree(old).query(points,distance_upper_bound=.08)[0]
                    if max(float(np.isfinite(d).mean()),float(np.isfinite(back).mean()))<.2:continue
                    new,cloud,info=_merge(g,points,old)
                    if info['matched']:
                        support.append((old_t,old_k))
                        g,points=new,cloud
            row.update(hist,associated_steps=[s[0] for s in support],associated_boxes=support,
                       points=len(points),size=list(map(float,g['size'])),
                       center=g['center'].tolist(),current_range=float(np.linalg.norm(g['center']-c[:2])))
            save(folder/'geometry.json',g)
            report.update(index=idx,folder=str(folder))
            # A single level action is enough only when the full estimated box fits.
            for a in row['cue']['actions']:
                if a not in (2,3):continue
                aim=tg.frame(g,c[:2],yaw+(30 if a==2 else -30),0.)
                if not aim:continue
                if any(np.linalg.norm(c-q)<.25 and np.linalg.norm(centroid-p0)<.35 for q,p0 in self.turns):
                    continue
                self.turns.append((c.copy(),centroid))
                row.update(reason='turn_only',aim=aim)
                return None,None,dict(report,status='turn_only',action=a)
            row['reason']='review'
            return g,points,dict(report,status='review')
        return None,None,report
