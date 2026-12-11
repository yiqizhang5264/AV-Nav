"""CPU reconstruction of four evaluated yaw utilities at the same real station."""
import numpy as np


def quant_labels(coords):
    k=np.floor(coords/.25).astype(np.int32)
    if np.max(np.abs(k),initial=0)>31:
        raise ValueError("The 3.5m rays escape the local key envelope")
    return (k[:,0]+32)*4096+(k[:,1]+32)*64+k[:,2]+32


def unknown_count(unobserved,K,E,occupied):
    yy,xx=np.where(unobserved)
    if not len(yy):return 0
    cam=np.column_stack([(xx-K[0,2])/K[0,0]*3.5,(yy-K[1,2])/K[1,1]*3.5,np.full(len(yy),3.5)]).astype(np.float32)
    R=E[:3,:3].astype(np.float32);t=E[:3,3].astype(np.float32)
    origin=-R.T@t
    pos=(cam-t)@R
    delta=pos-origin
    distances=np.linalg.norm(delta,axis=1)
    norm=delta/distances[:,None]
    seen=np.zeros(64**3,bool)
    edges=quant_labels(pos)
    for i in range(int(np.ceil(distances.max()/.25))+1):
        step=i*.25;inc=step<=distances
        if inc.any():seen[quant_labels(origin+norm[inc]*step)]=True
    seen[edges]=False
    inrange=np.all(np.abs(occupied)<=31,axis=1)
    seen[quant_labels(occupied[inrange].astype(np.float32)*.25)]=False
    return int(seen.sum())


def station(grid,K,qa,qb,st,obs_range):
    import torch
    import open3d as o3d
    from vlfm.utils.geometry_utils import xyz_yaw_to_extrinsic
    t=o3d.core
    p=np.asarray(qa[0],dtype=np.int32)
    coords=p.astype(np.float32)*.25
    height=(coords[:,2]>.2)&(coords[:,2]<1.8)
    ii,ok=grid.hashmap().find(t.Tensor(p))
    assert ok.numpy().all()
    tsdf=grid.attribute("tsdf")[ii].numpy().reshape(-1)
    data=[]
    for yaw in (0,90,-90,180):
        E=xyz_yaw_to_extrinsic(np.array([0.,0.,.88]),np.deg2rad(yaw))
        cam=coords@E[:3,:3].astype(np.float32).T+E[:3,3].astype(np.float32)
        uv=cam@K.astype(np.float32).T
        with np.errstate(divide="ignore",invalid="ignore"):
            x=np.nan_to_num(uv[:,0]/uv[:,2],nan=-1,posinf=-1,neginf=-1).astype(np.int64)
            y=np.nan_to_num(uv[:,1]/uv[:,2],nan=-1,posinf=-1,neginf=-1).astype(np.int64)
        visible=(uv[:,2]>0)&(uv[:,2]<5)&(x>=0)&(x<640)&(y>=0)&(y<480)
        field=np.zeros((480,640),np.float32);ok_idx=np.array([],int)
        render_passes=0
        first_difference=0
        if visible.any():
            kwargs=dict(block_coords=t.Tensor(p),
                intrinsic=t.Tensor(K.astype(np.float64)),extrinsic=t.Tensor(E.astype(np.float64)),width=640,height=480,
                render_attributes=["depth","color"],depth_scale=1.,depth_min=.5,depth_max=5.,
                weight_threshold=1.,trunc_voxel_multiplier=1.,range_map_down_factor=8)
            # Keep the TensorMap owner alive while copying its CPU view.
            ray_result=grid.ray_cast(**kwargs)
            first=ray_result["depth"].numpy().squeeze().copy()
            # The CPU kernel can repeatedly grow its range buffer to exactly the
            # failing count. Reserve headroom using duplicate coordinates; all
            # reported renders still receive the unmodified native block list.
            reserve=dict(kwargs,block_coords=t.Tensor(np.repeat(p,3,axis=0)))
            reserve_result=grid.ray_cast(**reserve)
            field=first
            for render_passes in range(2,6):
                ray_result=grid.ray_cast(**kwargs)
                next_field=ray_result["depth"].numpy().squeeze().copy()
                if np.array_equal(field,next_field):
                    field=next_field
                    break
                field=next_field
            else:
                raise ValueError("Open3D depth failed to stabilize on repeated queries")
            first_difference=int((first!=field).sum())
            ok_idx=np.flatnonzero(visible&height&(tsdf>=0))
            ok_idx=ok_idx[(uv[ok_idx,2]-field[y[ok_idx],x[ok_idx]]) < .25*1.3]
            if not len(ok_idx):
                field=np.zeros((480,640),np.float32)
        unknown=unknown_count(field==0,K,E,p)
        scores={}
        z=uv[ok_idx,2]
        flat=(y[ok_idx]*640+x[ok_idx]).astype(int)
        for rule in ("nearest","farthest"):
            confidence_depth=np.full((480,640),5.,dtype=np.float32)
            if len(flat):
                seq=np.argsort(-z if rule=="nearest" else z,kind="stable")
                confidence_depth.flat[flat[seq]]=z[seq]
            conf=st.compute_confidence_from_depth_torch(torch.from_numpy(confidence_depth),
                K[0,0],K[1,1],K[0,2],K[1,2],best_distance=obs_range,min_distance=0.,
                max_distance=2.5,alpha=.25,gamma=.05,w_d=.8,w_yaw=.1,w_pitch=.10,with_yaw_pitch=False,device="cpu")
            cand=conf.numpy().reshape(-1)[flat]
            vals={}
            for name,arm in [("native",qa),("float",qb)]:
                raw=arm[4][ok_idx].astype(np.float32)
                if len(raw) and raw.max()**2!=raw.min()**2:
                    raw=(raw**2-raw.min()**2)/(raw.max()**2-raw.min()**2)
                semantic=float(np.sum((1-arm[2][ok_idx].astype(np.float32))*raw*cand))*1.5
                vals[name]=dict(semantic=semantic,total=unknown*.007+semantic)
            scores[rule]=vals
        data.append(dict(yaw=yaw,unknown_voxels=unknown,exploration=unknown*.007,survived_cells=len(ok_idx),
                         duplicate_count=len(flat)-len(np.unique(flat)),render_passes=render_passes,
                         cold_vs_stable_depth_pixels=first_difference,scores=scores))
    best={}
    for rule in ("nearest","farthest"):
        best[rule]={}
        for arm in ("native","float"):
            vals=[r["scores"][rule][arm]["total"] for r in data]
            m=max(vals)
            best[rule][arm]=dict(yaw=data[int(np.argmax(vals))]["yaw"],ties=int(np.isclose(vals,m,rtol=0,atol=1e-7).sum()))
    return dict(choices=data,best=best)
