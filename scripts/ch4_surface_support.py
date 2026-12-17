"""Instance-local signed mask evidence on observed 3D samples, not category belief.
Caller verifies identity and supplies calibrated image projection in pixel-edge
coordinates (pixel centre = i+.5) and optical-axis depth in metres. One ledger
per object, one update per independent view. No simulator or semantic labels.
"""
import numpy as np

def depth_agreement(uvz, depth, tolerance=.08, near=.5, far=5.):
    q=np.asarray(uvz,dtype=float)
    z=np.asarray(depth)
    if q.ndim!=2 or q.shape[1]!=3 or z.ndim!=2 or not 0<=tolerance or not 0<near<far:
        raise ValueError('expected Nx3 u,v,z and HxW depth')
    u,v,d=q.T
    valid=(np.isfinite(q).all(axis=1)&(u>=0)&(u<z.shape[1])&(v>=0)&(v<z.shape[0])&(d>=near)&(d<=far))
    ix=np.flatnonzero(valid)
    col,row=np.floor(q[ix,:2]).astype(int).T
    seen=z[row,col]
    keep=np.isfinite(seen)&(seen>=near)&(seen<=far)&(np.abs(seen-d[ix])<=tolerance)
    return ix[keep],row[keep],col[keep]

def prompt_points(uvz, depth, signs, per_class=4, **kwargs):
    """For MobileSAM. signs are trusted 3D foreground +1 / other object -1 / unknown 0."""
    ix,y,x=depth_agreement(uvz,depth,**kwargs)
    label=np.asarray(signs)[ix]
    both=np.zeros(depth.shape,np.uint8)
    both[y[label==1],x[label==1]]=1
    both[y[label==-1],x[label==-1]]|=2
    coords=[]
    labels=[]
    for bit,value in [(1,1),(2,0)]:
        pts=np.argwhere(both==bit)[:,::-1]
        if not len(pts):continue
        d=np.sum((pts-pts.mean(axis=0))**2,axis=1)
        i=int(d.argmin())
        closest=np.full(len(pts),np.inf)
        for _ in range(min(per_class,len(pts))):
            coords.append(pts[i])
            labels.append(value)
            closest=np.minimum(closest,np.sum((pts-pts[i])**2,axis=1))
            i=int(closest.argmax())
    return np.asarray(coords,np.float32).reshape(-1,2),np.asarray(labels,np.int32)

class SurfaceSupport:
    """Non-destructive: tied evidence is held out, not deleted. Re-evaluate even inactive points."""
    def __init__(self):
        self.xyz=np.empty((0,3),float)
        self.yes=np.empty(0,np.int32)
        self.no=np.empty(0,np.int32)
        self.used=set()

    def observe(self, view, new_xyz, old_uvz, depth, mask, *, trusted, background=None, **kwargs):
        """Only new_xyz from a trusted positive mask may be admitted.
        background is a BOOLEAN known-negative support region; unknown by default.
        """
        if not trusted:return False
        if view in self.used:raise ValueError('duplicate view')
        p=np.asarray(new_xyz,float)
        m=np.asarray(mask,bool)
        b=np.zeros_like(m) if background is None else np.asarray(background,bool)
        if m.shape!=depth.shape or b.shape!=m.shape or np.any(b&m):
            raise ValueError('invalid foreground/background')
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or len(old_uvz)!=len(self.xyz):
            raise ValueError('bad point array or incomplete reprojection')
        ix,y,x=depth_agreement(old_uvz,depth,**kwargs)
        self.yes[ix[m[y,x]]]+=1
        self.no[ix[b[y,x]]]+=1
        self.xyz=np.vstack([self.xyz,p])
        self.yes=np.r_[self.yes,np.ones(len(p),np.int32)]
        self.no=np.r_[self.no,np.zeros(len(p),np.int32)]
        self.used.add(view)
        return True

    @property
    def score(self):
        return (1.+self.yes)/(2.+self.yes+self.no)

    @property
    def active(self):
        return self.yes>self.no
