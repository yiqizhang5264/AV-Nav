"""Object-relative triplet. Uses historical depth, a VLM prior and no task labels."""
import json,math,itertools
import numpy as np
import ch4_view_route as route


def unit(yaw):
    t=math.radians(yaw)
    return np.array([math.cos(t),math.sin(t)])


def infer(prior,archive):
    model=json.loads((prior/'geometry.json').read_bytes())
    m=json.loads((prior/'measurement.json').read_bytes())
    e,n=np.array(model['tangent']),np.array(model['front'])
    lo,hi=np.array(m['robust_bounds_along_tangent_front_up'])
    L,D,H=model['size']
    assert model['model']['front_sign']=='TOWARD_CAMERA'
    z0=m['visible_center_FLU'][2]
    grid=archive['ray']
    hist=[]
    for xy,h,T,z in zip(*(archive[k] for k in ['xy','h','mat','z'])):
        valid=(z>=.5)&(z<5.)
        p=(grid[valid]@T)*z[valid,None]+np.r_[xy,h]
        hist.append(p)
    p=np.vstack(hist)
    a,b=p[:,:2]@e,p[:,:2]@n
    strip=(abs(p[:,2]-z0)<=.05)&(b>=hi[1]-.8*D)&(b<=hi[1]+.12)
    counts=np.bincount(100+np.clip(np.floor(a[strip]*10).astype(int),-100,100),minlength=201)
    i=j=100+math.floor(5*(lo[0]+hi[0]))
    if counts[i]<10:raise ValueError('no continuous support at observed surface')
    while i>0 and counts[i-1]>=10:i-=1
    while j<200 and counts[j+1]>=10:j+=1
    bounds=[(i-100)/10,(j-99)/10]
    extent=bounds[1]-bounds[0]
    if extent<hi[0]-lo[0] or extent>1.25*model['intervals'][0][-1]:
        raise ValueError('ambiguous contact span')
    # Proxy errors, not statistically calibrated. Retain the VLM depth and height.
    sigma=(model['intervals'][0][2]-model['intervals'][0][0])/2
    fused=max(extent,(extent/.10**2+L/sigma**2)/(1/.10**2+1/sigma**2))
    center=np.mean(bounds)*e+(hi[1]-.5*D)*n
    g=dict(size=[fused,D,max(H,hi[2]-model.get('bottom_z_m',0.))],center=center,front=n,tangent=e,
           front_yaw_deg=model['front_yaw_deg'],prior=model,
           span=bounds,strip_support=counts[i:j+1],length_errors=[.1,sigma],seat=z0,
           coordinates='t262 FL m, positive yaw left, 0 at robot heading, z from floor',
           focal=m['focal_px'],height=m['height'])
    # Keep a 3 cm sample of the occupied surfaces for side-band screening.
    p=p[(np.linalg.norm(p[:,:2]-center,axis=1)<5)&(p[:,2]>.05)&(p[:,2]<2)]
    vox=np.unique(np.rint(p/.03).astype(int),axis=0)*.03
    return g,vox


def corners(g):
    L,D,H=g['size']
    return np.array([np.r_[g['center']+i*L/2*np.array(g['tangent'])+j*D/2*np.array(g['front']),g.get('bottom_z_m',0.)+k*H]
                     for i,j,k in itertools.product([-1,1],[-1,1],[0,1])])


def project(p,g,xy,yaw,pitch):
    v=p-np.r_[xy,g['height']]
    co,si=unit(yaw)
    c,s=unit(pitch)
    h=v[...,0]*co+v[...,1]*si
    z=h*c+v[...,2]*s
    u=320+g['focal']*(v[...,0]*si-v[...,1]*co)/np.maximum(z,.00001)
    w=240-g['focal']*(v[...,2]*c-h*s)/np.maximum(z,.00001)
    return u,w,z


def frame(g,xy,yaw,pitch,margin=0.,*,vertices=None):
    u,v,z=project(corners(g) if vertices is None else vertices,g,xy,yaw,pitch)
    box=[float(u.min()),float(v.min()),float(u.max()),float(v.max())]
    edge=min(box[0]/640,box[1]/480,1-box[2]/640,1-box[3]/480)
    if edge<margin or z.min()<.50 or z.max()>5.:return
    error=math.hypot((box[2]+box[0]-640)/1280,(box[3]+box[1]-480)/960)
    return dict(bbox=box,edge=edge,center_error=error,yaw=float(yaw),pitch=pitch)


def polar(g,x):
    delta=x-g['center']
    return float(np.linalg.norm(delta)),route.turn(math.degrees(math.atan2(delta[1],delta[0]))-g['front_yaw_deg'])


def ideal(g):
    result={}
    for slot,angle in zip('ABC',[-45,0,45]):
        theta=angle+g['front_yaw_deg']
        for r in np.arange(.6,4.51,.01):
            # Continuous aiming at object centre for ideal distance.
            xy=g['center']+r*unit(theta)
            pitch=math.degrees(math.atan2(g.get('bottom_z_m',0.)+g['size'][2]/2-g['height'],r))
            shot=frame(g,xy,route.turn(theta+180),pitch,.05)
            if shot:
                result[slot]=dict(xy=xy,angle=angle,r=r,**shot)
                break
        else:raise ValueError('no nominal range')
    return result


def aims(g,xy):
    r,ang=polar(g,xy)
    yaw=round(route.turn(g['front_yaw_deg']+ang+180)/30)*30
    res=[]
    for y,pitch in itertools.product([yaw,yaw-30,yaw+30],[0,-30]):
        f=frame(g,xy,route.turn(y),pitch)
        if f:res.append(f)
    return sorted(res,key=lambda v:v['center_error'])


def band_clear(g,xy,shot,vox):
    # Missing rays are pending until all native edge pixels are checked live.
    u,v,z=project(vox,g,xy,shot['yaw'],shot['pitch'])
    band=((u>=0)&(u<32))|((u>=608)&(u<640))
    return not (band&(v>=0)&(v<480)&(z>.05)&(abs((u-320)*z/g['focal'])<.6)).any()


def shortlist(g,start,free,wanted,vox,locked,invalid):
    # All candidates share a connected component with the actual robot.
    from scipy.ndimage import label as connected
    labels,_=connected(free)
    label=labels[route.cell(start)]
    if not label:return [],{}
    pts=(np.argwhere(labels==label)-route.O)*route.CELL
    rel=pts-g['center']
    r=np.linalg.norm(rel,axis=1)
    ang=(np.degrees(np.arctan2(rel[:,1],rel[:,0]))-g['front_yaw_deg']+180)%360-180
    ok=(r<4.5)&(r>.5)&(abs(ang)<90)
    for q in locked:ok&=np.linalg.norm(pts-q,axis=1)>=.2
    for q in invalid:ok&=np.linalg.norm(pts-q,axis=1)>=.15
    rank=np.hypot(r-wanted['r'],wanted['r']*np.radians(ang-wanted['angle']))
    count=dict(front_half=int(ok.sum()),fov_miss=0,side_miss=0)
    candidates=[]
    for k in np.argsort(np.where(ok,rank,np.inf)):
        if not ok[k]:break
        xy=pts[k]
        shots=aims(g,xy)
        if not shots:
            count['fov_miss']+=1
            continue
        near=vox[(abs(vox[:,0]-xy[0])<1.3)&(abs(vox[:,1]-xy[1])<1.3)]
        valid=next((s for s in shots if band_clear(g,xy,s,near)),None)
        if not valid:
            count['side_miss']+=1
            continue
        candidates.append(dict(xy=xy,angle=ang[k],r=r[k],dev=rank[k],**valid))
        if len(candidates)==12:break
    return candidates,count


def order_triplet(g,free,chosen,start):
    def path(a,b):
        cells=route.search(free,route.cell(a),route.cell(b))
        if not cells:return math.inf
        return sum(math.dist(v,w) for v,w in zip(cells,cells[1:]))*route.CELL
    mat={(a,b):path(start if a=='X' else chosen[a]['xy'],chosen[b]['xy'])
         for a in 'XABC' for b in 'ABC' if a!=b}
    costs={''.join(p):sum(mat[a,b] for a,b in zip(('X',)+p,p)) for p in itertools.permutations('ABC')}
    return min(costs,key=costs.get),costs
