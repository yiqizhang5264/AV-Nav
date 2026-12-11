"""Trace the 5 m Habitat sensor boundary into the deployed native object map."""
import argparse
import json
import os
from pathlib import Path
import sys
import hashlib
from voxel_context_source import HISTORICAL,POLICY,digest,put


def main(a):
    os.chdir(POLICY);sys.path[:]=[str(POLICY),*filter(None,json.loads(HISTORICAL.read_text())["paths"])]
    import numpy as np
    import cv2
    import inspect
    from omegaconf import OmegaConf
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from depth_camera_filtering import filter_depth
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from vlfm.utils.geometry_utils import get_fov
    cv2.setNumThreads(1)
    cfg=OmegaConf.load(a.config)
    conf=cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
    assert (conf.min_depth,conf.max_depth,conf.width,conf.height,conf.hfov,conf.normalize_depth)==(.5,5.,640,480,79,True)
    sensor=HabitatSimDepthSensor(conf)
    fx=320/np.tan(np.deg2rad(79/2))
    fov=get_fov(fx,640)
    rows=[json.loads(l) for l in a.handoff.read_text().splitlines()]
    goal=[r for r in rows if (r["scene"],r["row_index"])==("JptJPosx1Z6",10756)]
    # Use the first deterministic zero-overlap stay; the same-image unsaturated sentinel is selected by source index.
    controls=sorted((r for r in rows if r["arm"]=="stay" and max((x["mask_iou"] for x in r["top_gt"]),default=0)==0),
        key=lambda r:r["row_sha256"])
    if not controls or len(goal)!=7:raise ValueError("Unexpected frozen inputs")
    a.out.mkdir(parents=True,exist_ok=False)
    put(a.out/"provenance.json",dict(config=str(a.config),config_sha=digest(a.config.read_bytes()),handoff=str(a.handoff),
        handoff_sha=digest(a.handoff.read_bytes()),sensor_source=str(inspect.getfile(HabitatSimDepthSensor)),
        source_sha={str(p):digest(p.read_bytes()) for p in [Path(inspect.getfile(HabitatSimDepthSensor)),
            Path(inspect.getfile(ObjectPointCloudMap)),Path(inspect.getfile(filter_depth))]},
        target=goal[0]["row_sha256"],control=controls[0]["row_sha256"],measurement="training-independent development input replay"))
    results=[]
    for r in goal+[controls[0]]:
        p=a.src/(r["scene"]+"_"+str(r["row_index"]))/(r["arm"]+".npz")
        z=np.load(p);raw=z["depth"];mask=z["predicted_mask"]
        assert digest(raw.tobytes())==r["metric_sha"] and digest(mask.tobytes())==r["mask_sha"]
        norm=sensor.get_observation({sensor.uuid:raw}).squeeze()
        formula=(np.clip(raw,.5,5)-.5)/4.5
        assert np.array_equal(norm,formula)
        filt=filter_depth(norm.copy(),blur_type=None)
        object_metric=np.where(filt==0,1.,filt)*4.5+.5
        def pixel(u,v):
            return dict(u=int(u),v=int(v),raw=float(raw[v,u]),habitat=float(norm[v,u]),filtered=float(filt[v,u]),
                        voxel_metric=float(filt[v,u]*4.5+.5),object_metric=float(object_metric[v,u]))
        sentinels={}
        for name,scope in [("in_range",(raw>1)&(raw<4.5)),("far",raw>5),("zero_input",raw==0),
                           ("near", (raw>0)&(raw<.5))]:
            iy,ix=np.where(scope)
            if len(ix):
                j=int(np.argmin((ix-320)**2+(iy-240)**2))
                sentinels[name]=pixel(ix[j],iy[j])
        out=dict(scene=r["scene"],row_index=r["row_index"],arm=r["arm"],category=r["category"],
            designated_negative=r is controls[0],top_mask_iou=max((x["mask_iou"] for x in r["top_gt"]),default=0),
            exact_normalizer_input_pixels=int(raw.size),max_abs_norm_error=float(np.max(np.abs(norm-formula))),
            mask_pixels=int(mask.sum()),mask_far=int((mask&(raw>5)).sum()),
            mask_filter_zero=int((mask&(filt==0)).sum()),raw_above5_clips_to1=int(((raw>5)&(norm==1)).sum()),
            sentinels=sentinels,reviews=r["review"],outer_offset=r["outer_offset"],trials=[])
        for old in r["trials"]:
            seed=old["seed"];expected=old["native"]["goal"]
            cloud=ObjectPointCloudMap(erosion_size=5);cloud.reset()
            if not r["outer_offset"]:
                np.random.seed(seed)
                cloud.update_map(r["category"],filt,mask.astype(np.uint8),np.eye(4),.5,5.,fx,fx)
            pts=cloud.clouds.get(r["category"], np.empty((0,4)))
            native_before=len(pts)
            flags=dict(points=native_before,confirmed=int((pts[:,3]==1).sum()),
                       temporary=int((pts[:,3]!=1).sum()),temporary_groups=len(set(pts[pts[:,3]!=1,3].tolist())),
                       optical_x_range=([float(pts[:,0].min()),float(pts[:,0].max())] if len(pts) else None))
            cloud.update_explored(np.eye(4),5.,fov)
            n_after=len(cloud.clouds.get(r["category"],[]))
            actual=None;cleanup=None
            if cloud.has_object(r["category"]):
                xy=cloud.get_best_object(r["category"],np.zeros(2))
                candidates=cloud.get_target_cloud(r["category"])
                point=cloud._get_closest_point(candidates,np.zeros(2))
                assert np.allclose(point[:2],xy)
                x,y,h=point[:3]
                u=int(round(320-y*fx/x));v=int(round(240-h*fx/x))
                actual=dict(**pixel(u,v),native_optical_x=float(x),native_xyz=[float(k) for k in point[:3]],
                    permanent=bool(point[3]==1))
                if expected:
                    assert np.allclose(expected["camera_xyz"],point[:3],rtol=0,atol=1e-6)
                    assert abs(expected["raw_depth_m"]-raw[v,u])<1e-5
                # Controlled cone only. Aim from exactly 1m behind the same camera-forward point.
                closer=np.eye(4);closer[:3,3]=point[:3]-[1,0,0]
                before_second=len(cloud.clouds[r["category"]]);cloud.update_explored(closer,5.,fov)
                cleanup=dict(before=before_second,after=len(cloud.clouds[r["category"]]),point_distance=1.,artificial_pose=True)
            if bool(actual)!=bool(expected): raise ValueError("Independent goal differs from archived control")
            assert old["native"]["before_clear"]==native_before and old["native"]["after_clear"]==n_after
            out["trials"].append(dict(seed=seed,flags=flags,after_same_pose=n_after,goal=actual,closer_cone_control=cleanup))
        results.append(out)
    put(a.out/"measurements.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ["src","handoff","config","out"]:p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
