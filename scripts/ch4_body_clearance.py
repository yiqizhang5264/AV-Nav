"""Optional geometric audit on frozen actions; reads no target labels or navmesh.
Inputs at time t are measured depth and pose only. No hit never certifies free space.
"""
import math
import numpy as np


def swept_hits(cloud, a, b, foot, radius, height):
    """Surface samples intersecting the upright body swept along a flat segment."""
    p = np.asarray(cloud)
    if p.ndim != 2 or p.shape[1] != 3 or min(radius,height)<=0:
        raise ValueError("require Nx3 and positive body dimensions")
    a,b = np.asarray(a,float),np.asarray(b,float)
    if a.shape != (2,) or b.shape != (2,) or not np.isfinite([*a,*b,foot,radius,height]).all():
        raise ValueError('nonfinite pose or body')
    v = b-a
    dz = p[:,2]-foot
    # Floor point itself is excluded. This test assumes a locally flat floor.
    subset = p[(dz>0)&(dz<=height)&np.isfinite(p).all(1)]
    delta = subset[:,:2]-a
    s = np.clip((delta@v)/max(1.e-20,v@v),0,1)
    r = delta-s[:,None]*v
    distance = np.linalg.norm(r,axis=1)
    inside = distance<=radius
    answer = dict(n=int(inside.sum()), status='hit' if inside.any() else 'unresolved',
                  nearest_m=float(distance.min()) if len(distance) else None)
    if inside.any():
        q = subset[inside,2]-foot
        answer['height_m'] = [float(q.min()),float(q.max())]
        answer['nearest_point'] = subset[distance.argmin()].tolist()
    return answer


class DepthAudit:
    """Reconstruct OpenFusion geometry, and separately retain measured depth endpoints.
    Reference frame for queries is t262 forward-left-up. Fusion uses episode axes.
    """
    def __init__(self,ep,dp,origin,axis,focal,agent_config,step):
        import open3d as o3d
        from config.openspace.build import get_config
        from vlfm.mapping.openfusion.state import CFState
        from habitat.utils.geometry_utils import quaternion_from_coeff
        import quaternion
        from types import SimpleNamespace
        self.base=np.asarray(ep['start_position'])
        R=quaternion.as_rotation_matrix(quaternion_from_coeff(ep['start_rotation']))
        self.episode=np.column_stack((-R[:,2],-R[:,0],R[:,1]))
        self.frame=np.column_stack((axis,[0.,1.,0.]))
        self.origin=origin.copy()
        self.r=agent_config.radius
        self.h=agent_config.height
        self.step=step
        self.near,self.far=dp['min_depth'],dp['max_depth']
        self.sensor=SimpleNamespace(uuid='depth',min_depth_value=self.near,max_depth_value=self.far,
                                    normalize_depth=dp['normalize_depth'])
        assert dp['normalize_depth'] and dp['width']==640 and dp['height']==480
        intr=np.array([[focal,0.,320.],[0.,focal,240.],[0.,0.,1.]])
        p=get_config(dataset='hm3d')
        assert p['algo']=='cfusion'
        self.state=CFState(intr,p['depth_scale'],self.far,self.near,p['voxel_size'],
                           p['block_resolution'],p['block_count'],device=p['device'].upper(),
                           img_size=(640,480))
        self.raw=[]
        self.frames=0
        self.params=dict(open3d=o3d.__version__,resolution_m=p['voxel_size'],weight_threshold=1.,
                         extract='cpu',fusion=p['device'],
                         sensor=[self.near,self.far],radius_m=self.r,height_m=self.h,
                         forward_m=self.step,stride_vu=[5,4],tsdf_axes=self.episode.tolist())
        self.last=None

    def observe(self,obs,t,R,grid):
        from scipy.spatial import cKDTree
        from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
        from depth_camera_filtering import filter_depth
        self.frames+=1
        self.last=None
        # Unfilled, pre-filter depth only. No horizontal slice. Index in 3D.
        z=obs['depth'][::5,::4]
        valid=np.isfinite(z)&(z>=self.near)&(z<self.far)
        p=(grid[::5,::4][valid]*z[valid,None])@(R.T@self.frame)+(t-self.origin)@self.frame
        if len(p):
            self.raw.append(cKDTree(p))
        # Same camera extrinsic convention as the deployed projection, using measured sensor pose.
        D=HabitatSimDepthSensor.get_observation(self.sensor,{"depth":obs['depth'].copy()})
        filtered=filter_depth(D.reshape(480,640),blur_type=None)
        if filtered.max()==filtered.min():return
        ext=np.eye(4)
        ext[:3,:3]=np.diag([1.,-1.,-1.])@R.T@self.episode
        ext[:3,3]=-ext[:3,:3]@((t-self.base)@self.episode)
        self.state.update(np.ascontiguousarray(obs['rgb'][:,:,:3]),filtered,ext,
                          float(t[1]-self.base[1]-self.h),res_dict={})

    def close(self):
        import open3d as o3d
        import gc
        self.raw.clear()
        self.state=None
        self.last=None
        gc.collect()
        o3d.core.cuda.synchronize()
        o3d.core.cuda.release_cache()

    def check(self,a,b,foot):
        if self.last is None:
            # Extract from a CPU copy so the query never holds the GPU fusion buffers.
            import open3d as o3d
            mirror=self.state.world.to(o3d.core.Device('CPU:0'),copy=True)
            cloud=mirror.extract_point_cloud(weight_threshold=1.0)
            pts=cloud.point.positions.cpu().numpy()
            self.last=(pts@self.episode.T+self.base-self.origin)@self.frame
        center=np.r_[(np.asarray(a)+b)*.5,foot+.5*self.h]
        around=math.hypot(.5*self.h,.5*math.dist(a,b)+self.r+.50)
        raw=[]
        for tree in self.raw:
            ids=tree.query_ball_point(center,around)
            if len(ids):raw.append(tree.data[ids])
        raw=np.vstack(raw) if raw else np.empty((0,3))
        return dict(tsdf=swept_hits(self.last,a,b,foot,self.r,self.h),
                    raw=swept_hits(raw,a,b,foot,self.r,self.h),frames=self.frames,
                    surface_samples=len(self.last))

    def step_goal(self,agent,before):
        import quaternion
        R=quaternion.as_rotation_matrix(agent.get_state().rotation)
        return before+self.step*(-R[:,2]@self.frame[:,:2])
