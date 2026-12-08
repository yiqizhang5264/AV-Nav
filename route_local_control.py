"""Roll out frozen PointNav and original near-object actions from verified target handoff, holding its aim."""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","route","candidate","obs","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    wave=a.root/"experiments/aa_wave1_20261203_01"
    hist=json.loads((wave/"arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    deploy=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    sys.path[:]=[str(deploy),str(a.root/"scripts"),*[s for s in hist if s]]
    import cv2
    import habitat_sim as hs
    import numpy as np
    import torch
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff, quaternion_rotate_vector
    from replay_blacklist_pointnav import original_method,WEIGHT,PINNED
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    from verify_full_opportunities import path_efficiency
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    for f,d in PINNED.items():
        assert geo.checksum(deploy/f)==d
    candidate=json.loads((a.candidate/"candidate.json").read_text())
    assert json.loads((a.candidate/"verification.json").read_text())["decision"]=="yes"
    route=json.loads(a.route.read_text())
    uid=route["uid"]
    with (a.root/"data/episode_master_index.csv").open() as f:
        row=next(v for v in csv.DictReader(f) if v["episode_uid"]==uid)
    old=geo.read_actions(row)
    ingested=route["arms"]["alternative"]
    onset=candidate["t"]
    k=onset-route["t"]
    prefix=old[:route["t"]]+[s["action"] for s in ingested["steps"][:k]]
    aim=np.asarray(candidate["trials"][0]["aim_xy"])
    assert all(np.array_equal(aim,s["aim_xy"]) for s in candidate["trials"])
    prev=ingested["policy_xy"]
    assert np.linalg.norm(aim-prev)>.1
    run,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,groups,_=geo.episode_geometry(row,run)
    views=np.concatenate([x[2] for x in groups])
    radius=flat["habitat.task.measurements.success.success_distance"]
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    dep=hs.CameraSensorSpec()
    dep.uuid,dep.sensor_type,dep.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    dep.resolution,dep.position,dep.orientation,dep.hfov=specs[0].resolution,specs[0].position,specs[0].orientation,specs[0].hfov
    cfg.agents[0].sensor_specifications=specs+[dep]
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    ag=eng.get_agent(0)
    geom=hs.MultiGoalShortestPath()
    geom.requested_ends=views
    def legal(pos):
        geom.requested_start=pos
        assert eng.pathfinder.find_path(geom)
        return float(geom.geodesic_distance)
    try:
        assert max(check_start(eng,ep))<1e-5
        pos=ag.get_state().position
        initial=legal(pos)
        length=0.
        for cmd in prefix:
            apply(ag,cmd,tilt)
            after=ag.get_state().position
            length+=float(np.linalg.norm(after-pos))
            pos=after
        expected=np.load(a.obs)
        onset_obs=eng.get_sensor_observations()
        assert np.array_equal(onset_obs["depth"],expected["depth"])
        assert np.array_equal(onset_obs["rgb"][:,:,:3],expected["rgb"])
        assert np.array_equal(onset_obs["semantic"],expected["labels"])
        assert np.allclose(pos,expected["body"],rtol=0,atol=1e-6) and expected["pitch"]==0
        rs=flat["habitat_baselines.rl.policy.pointnav_stop_radius"]
        wp=deploy/flat["habitat_baselines.rl.policy.pointnav_policy_path"]
        assert geo.checksum(wp)==WEIGHT
        fn=original_method(deploy,torch,np)
        wrapped=WrappedPointNavResNetPolicy(str(wp))
        s=SimpleNamespace(_pointnav_policy=wrapped,_last_goal=np.array(prev),
                          _depth_image_shape=tuple(flat["habitat_baselines.rl.policy.depth_image_shape"]),
                          _pointnav_stop_radius=rs,_policy_info={},_stop_action=torch.tensor([[0]],device="cuda"))
        qstart=quaternion_from_coeff(ep["start_rotation"])
        depthcam={k.rsplit(".",1)[-1]:v for k,v in flat.items() if k.startswith("habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.")}
        sensor=SimpleNamespace(uuid="depth",min_depth_value=depthcam["min_depth"],max_depth_value=depthcam["max_depth"],normalize_depth=depthcam["normalize_depth"])
        last=float("inf"); count=0; rows=[]; status="budget"
        for t in range(onset,len(old)):
            st=ag.get_state()
            norm=quaternion_rotate_vector(qstart.inverse(),np.array(pos,dtype=np.float32)-np.array(ep["start_position"],dtype=np.float32)).astype(np.float32)
            xy=np.array([-norm[2],-norm[0]])
            heading=float(HeadingSensor._quat_to_xy_heading(None,st.rotation.inverse()*qstart)[0])
            rho=float(np.linalg.norm(aim-xy))
            if rho<2 and t>onset:
                count+=1
            rec=dict(t=t,xyz=pos.tolist(),policy_xy=xy.tolist(),heading=heading,rho_m=rho,near_count=count,legal_m=legal(pos))
            if count>20:
                rec.update(action=None,reason="historical_approach_count_exceeded")
                rows.append(rec);status="candidate_would_be_revoked";break
            if rho<1.:
                if rho<=.6 or abs(rho-last)<.1:
                    cmd,reason=0,"historical_near_stop"
                else:
                    cmd,reason=1,"historical_near_forward";last=rho
            else:
                last=rho
                deps=eng.get_sensor_observations()["depth"]
                depth=HabitatSimDepthSensor.get_observation(sensor,{"depth":deps})
                s._num_steps=t
                s._observations_cache=dict(robot_xy=xy,robot_heading=heading,nav_depth=torch.from_numpy(depth[None]).cuda())
                with torch.inference_mode():
                    cmd=int(fn(s,aim,stop=True).item())
                reason="original_pointnav"
            rec.update(action=cmd,reason=reason);rows.append(rec)
            if cmd==0:
                status="STOP";break
            apply(ag,cmd,tilt)
            after=ag.get_state().position
            length+=float(np.linalg.norm(after-pos));pos=after
        success=int(status=="STOP" and legal(pos)<radius)
        rec=dict(uid=uid,onset=onset,acceptance_verified=True,target_point=aim.tolist(),prior_frontier=prev,
                 target_shift_m=float(np.linalg.norm(aim-prev)),weights_sha=WEIGHT,controller_source=PINNED,
                 root_verified_rgb_depth_semantic=True,held_aim=True,rechecked_perception=False,protocol_radius_m=radius,
                 pointnav_stop_radius=rs,native_actions=rows,status=status,success=success,steps=onset+sum(r["action"] is not None for r in rows),
                 final_legal_m=legal(pos),full_path_m=length,spl=path_efficiency(initial,legal(pos),length,success)["spl"])
        with a.out.open("x") as f:
            json.dump(rec,f,indent=1,allow_nan=False)
        print(status,rec["steps"],rec["success"],rec["spl"],rec["final_legal_m"])
    finally:
        eng.close()


if __name__=="__main__":
    main()
