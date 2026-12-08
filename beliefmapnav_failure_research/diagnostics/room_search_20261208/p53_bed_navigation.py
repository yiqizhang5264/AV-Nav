"""Navigate to the accepted depth-derived point after the step-160 turn using the deployed PointNav."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "frames", "qwen", "cloud", "out"]:
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    deployed = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    src = a.root/"checkout/beliefmapnav_failure_research/scripts"
    wave = a.root/"experiments/aa_wave1_20261203_01"
    hist = json.loads((wave/"arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    sys.path[:] = [str(deployed), str(src), str(a.root/"named_review_20261207/scripts"), *[s for s in hist if s]]
    import cv2
    import habitat_sim as hs
    import numpy as np
    import torch
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff, quaternion_rotate_vector
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from restore_native_sensor_snapshot import apply
    from replay_full_opportunities import check_start,run_config
    from replay_blacklist_pointnav import original_method,PINNED,WEIGHT
    from panel_checks import circles

    uid="p53SfW6mjZe:49"
    assert hs.__version__.split("+")[0]=="0.2.5"
    for f,expected in PINNED.items():
        assert geo.checksum(deployed/f)==expected, f
    row=next(r for r in geo.read_csv(a.root/"data/episode_master_index.csv") if r["episode_uid"]==uid)
    run,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,groups,dsha=geo.episode_geometry(row,run)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    pre="habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    dp={k[len(pre):]:v for k,v in flat.items() if k.startswith(pre)}
    depth=hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[dp["height"],dp["width"]],dp["position"],dp["orientation"],dp["hfov"]
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    ag=eng.get_agent(0)
    distance=geo.distance_query(hs,eng.pathfinder,np.concatenate([g[2] for g in groups]))
    dist_thr=flat["habitat.task.measurements.success.success_distance"]
    start=quaternion_from_coeff(ep["start_rotation"])
    dsensor=SimpleNamespace(uuid="depth",min_depth_value=dp["min_depth"],max_depth_value=dp["max_depth"],normalize_depth=dp["normalize_depth"])
    def pose():
        state=ag.get_state()
        local=quaternion_rotate_vector(start.inverse(),state.position-np.asarray(ep["start_position"],dtype=np.float32))
        xy=np.array([-local[2],-local[0]],dtype=np.float32)
        heading=float(HeadingSensor._quat_to_xy_heading(None,state.rotation.inverse()*start)[0])
        return xy,heading
    with gzip.open(a.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        actions=[s["action"] for s in next(r for r in map(json.loads,f) if r["episode_uid"]==uid)["rows"]]
    assert len(actions)==500 and actions[160]==1
    verified=next(r for r in map(json.loads,(a.qwen/"records.jsonl").read_text().splitlines())
                  if r["view"]=="t160_right30" and r["branch"]=="corrected_dino")
    assert verified["allowed_to_call_cloud_update"] and verified["decision"]=="yes"
    cloud=next(r for r in json.loads((a.cloud/"result.json").read_text())["results"]
               if r["view"]=="t160_right30" and r["detector"]=="bed ." and r["index"]==verified["chosen_index"])
    assert all(t["has_object"] and t["relative_goal_xy_m"]==cloud["trials"][0]["relative_goal_xy_m"] for t in cloud["trials"])
    rel=np.array(cloud["trials"][0]["relative_goal_xy_m"])
    prefix="habitat_baselines.rl.policy."
    weights=deployed/flat[prefix+"pointnav_policy_path"]
    assert geo.checksum(weights)==WEIGHT
    wrapper=WrappedPointNavResNetPolicy(str(weights))
    act=original_method(deployed,torch,np)
    state=SimpleNamespace(_pointnav_policy=wrapper,_depth_image_shape=tuple(flat[prefix+"depth_image_shape"]),
                          _pointnav_stop_radius=flat[prefix+"pointnav_stop_radius"],_policy_info={},
                          _stop_action=torch.tensor([[0]],device="cuda"))
    a.out.mkdir(parents=True,exist_ok=False)
    answers=[]
    try:
        assert max(check_start(eng,ep))<=.00001
        poses=[]
        for i,k in enumerate(actions[:160]):
            poses.append(ag.get_state().position.copy())
            apply(ag,k,tilt)
        original=eng.get_sensor_observations()["rgb"][:,:,:3]
        assert np.array_equal(original,cv2.cvtColor(cv2.imread(str(a.frames/"t160_original.png")),cv2.COLOR_BGR2RGB))
        poses.append(ag.get_state().position.copy())
        apply(ag,3,tilt)
        obs=eng.get_sensor_observations()
        assert np.array_equal(obs["rgb"][:,:,:3],cv2.cvtColor(cv2.imread(str(a.frames/"t160_right30.png")),cv2.COLOR_BGR2RGB))
        xy,heading=pose()
        c,s=np.cos(heading),np.sin(heading)
        target=xy+np.array([[c,-s],[s,c]])@rel
        previous=[]
        for i in (159,160):
            im=cv2.imread(str(Path(row["image_dir"])/f"{i}.jpg"))
            p1,s1=circles(im[:,2333:3333])
            p2,s2=circles(im[:,3383:4383])
            assert min(s1,s2)>=.85 and np.linalg.norm(np.subtract(p1,p2))<=1.5
            centre=(500-np.asarray(p1)[::-1]-.5)/20
            delta=float(np.linalg.norm(centre-target))
            assert delta>.1 + np.sqrt(2)*.05
            previous.append(dict(t=i,selected_uv=[int(j) for j in p1],xy=centre.tolist(),delta_m=delta))
        state._last_goal=np.asarray(previous[-1]["xy"])
        last_distance=float("inf")
        near_count=0
        travelled=0.
        for t in range(161,500):
            robot,angle=pose()
            dist=float(np.linalg.norm(target-robot))
            at=ag.get_state().position.copy()
            official=distance(at)
            px=sum(int((obs["semantic"]==sid).sum()) for sid in (194,553,696,697,698,699,755,756,791))
            state._num_steps=t
            if t>161 and dist<2.:
                near_count+=1
            if near_count>20:
                action=None
                dispatch="revoke"
            elif dist<1.:
                action=0 if (dist<=.6 or abs(dist-last_distance)<.1) else 1
                dispatch="near_goal_stop" if action==0 else "near_goal_forward"
                last_distance=dist
            else:
                d=HabitatSimDepthSensor.get_observation(dsensor,{"depth":obs["depth"]})
                state._observations_cache=dict(robot_xy=robot,robot_heading=angle,nav_depth=torch.from_numpy(d[None]).cuda())
                with torch.inference_mode():
                    action=int(act(state,target,stop=True).item())
                dispatch="pointnav"
                last_distance=dist
            answers.append(dict(t=t,xy=robot.tolist(),heading=angle,distance_to_cloud_point_m=dist,
                                distance_to_legal_view_m=official,gt_pixels=px,near_count=near_count,
                                action=action,dispatch=dispatch,path_since_turn_m=travelled))
            if action in (None,0):
                break
            apply(ag,action,tilt)
            travelled+=float(np.linalg.norm(ag.get_state().position-at))
            obs=eng.get_sensor_observations()
        stopped=answers[-1]["action"]==0
        final=distance(ag.get_state().position)
        success=stopped and final<dist_thr
        source_prefix=sum(float(np.linalg.norm(v-w)) for w,v in zip(poses,poses[1:]))
        total=source_prefix+travelled
        shortest=distance(poses[0])
        out=dict(uid=uid,observed_t160_action=1,forced_action=3,candidate_time=161,available_decisions=339,
                 weight_sha256=WEIGHT,policy_hashes=PINNED,script_sha256=geo.checksum(Path(__file__)),
                 dataset_sha256=dsha,condition="Perception-derived single fixed goal, no subsequent detector calls or frontier policy", 
                 source_mask=verified["annotation"],initial_xy=xy.tolist(),initial_heading=heading,candidate_policy_xy=target.tolist(),
                 candidate_relative_xy=rel.tolist(),prior_frontier_checks=previous,episode_threshold_m=dist_thr,
                 stop=stopped,local_branch_success=success,terminal_official_distance_m=final,
                 minimum_official_distance_m=min(v["distance_to_legal_view_m"] for v in answers),
                 path_before_turn_m=source_prefix,path_after_turn_m=travelled,full_path_m=total,shortest_m=shortest,
                 implied_spl=shortest/max(shortest,total) if success else 0,rows=answers)
        with (a.out/"result.json").open("x") as f:
            json.dump(out,f,indent=2)
    finally:
        eng.close()
    print(len(answers),stopped,success,final,flush=True)


if __name__=="__main__":
    main()
