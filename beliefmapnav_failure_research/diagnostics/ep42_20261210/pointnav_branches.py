"""Conditional fixed-goal navigation from the registered couch observations."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "run", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--gate-only", type=Path, help="Run only the original pose with its supplied near-gate-bypassed perceptual goal")
    args = parser.parse_args()
    deployed = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    hist = args.root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json"
    sys.path[:] = [str(deployed), str(args.root/"checkout/beliefmapnav_failure_research/scripts"),
                   str(args.root/"named_review_20261207/scripts"), *filter(None,json.loads(hist.read_text())["paths"])]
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
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    from replay_blacklist_pointnav import original_method,PINNED,WEIGHT
    from panel_checks import selected

    uid = "p53SfW6mjZe:42"
    idx = next(r for r in geo.read_csv(args.root/"data/episode_master_index.csv") if r["episode_uid"] == uid)
    run, flat, config = run_config(Path(idx["provenance_path"]).with_name("stderr.log"))
    ep, mesh, _, groups, dsha = geo.episode_geometry(idx,run)
    views = {v["name"]:v for v in json.loads((args.run/"views/views.json").read_text())}
    render = json.loads((args.run/"views/render.json").read_text())
    with gzip.open(args.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        original = next(r["rows"] for r in map(json.loads,f) if r["episode_uid"]==uid)
    actions = [r["action"] for r in original]
    assert len(actions)==500 and all(r["mode"] != "navigate" for r in original[:263])
    assert hashlib.sha256(bytes(actions)).hexdigest()==render["action_hash"]
    assert dsha==render["dataset_hash"] and hs.__version__.split("+")[0]=="0.2.5"
    for f,expected in PINNED.items():
        assert geo.checksum(deployed/f)==expected, f
    perc = json.loads((args.run/"perception/results.json").read_text())
    if args.gate_only:
        r = next(t for t in json.loads(args.gate_only.read_text())["trials"] if t["seed"]==0)
        tasks = [("history_262",r["goal_xy"])]
    else:
        tasks=[]
        for view in perc["results"]:
            if view["name"] not in ("side_right2","retreat4_same","retreat4_left"):
                continue
            assert len(view["admissions"])==1
            trial=next(t for t in view["admissions"][0]["trials"] if t["seed"]==0)
            assert trial["policy_admissible_if_vqa_yes"] and view["rgb_sha256"]==views[view["name"]]["rgb_sha256"]
            tasks.append((view["name"],trial["conditional_goal_camera_xy"]))
        assert len(tasks)==3
    cfg,_ = motion.create_config(hs,idx,ep,mesh,run,flat)
    specs,cam,tilt = sem.camera_and_actions(hs,flat)
    prefix = "habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    dp = {k[len(prefix):]:v for k,v in flat.items() if k.startswith(prefix)}
    depth = hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[dp["height"],dp["width"]],dp["position"],dp["orientation"],dp["hfov"]
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    agent = eng.get_agent(0)
    start=quaternion_from_coeff(ep["start_rotation"])
    dp_sensor=SimpleNamespace(uuid="depth",min_depth_value=dp["min_depth"],max_depth_value=dp["max_depth"],normalize_depth=dp["normalize_depth"])
    pp="habitat_baselines.rl.policy."
    weights=deployed/flat[pp+"pointnav_policy_path"]
    assert geo.checksum(weights)==WEIGHT
    wrapper=WrappedPointNavResNetPolicy(str(weights))
    act=original_method(deployed,torch,np)
    limit=flat["habitat.task.measurements.success.success_distance"]

    def pose():
        state=agent.get_state()
        local=quaternion_rotate_vector(start.inverse(),state.position-np.asarray(ep["start_position"],dtype=np.float32))
        xy=np.array([-local[2],-local[0]],dtype=np.float32)
        return xy,float(HeadingSensor._quat_to_xy_heading(None,state.rotation.inverse()*start)[0])

    def observe_rgb_hash():
        obs=eng.get_sensor_observations()
        return obs, hashlib.sha256(obs["rgb"][:,:,:3].tobytes()).hexdigest()

    args.output.mkdir(exist_ok=False,parents=True)
    results=[]
    try:
        for name,rel in tasks:
            v=views[name]
            assert v["step"]==262 and len(rel)==2
            # Only the offline metric has access to the union of legal viewpoints.
            distance=geo.distance_query(hs,eng.pathfinder,np.concatenate([g[2] for g in groups]))
            assert max(check_start(eng,ep))<1e-5
            p_start=agent.get_state().position.copy()
            prefix_m=0.
            for action in actions[:262]:
                before=agent.get_state().position.copy()
                apply(agent,action,tilt)
                prefix_m+=float(np.linalg.norm(agent.get_state().position-before))
            assert observe_rgb_hash()[1]==v["prefix_rgb_sha256"]
            for action in v["actions"]:
                apply(agent,action,tilt)
            obs, rgb_hash=observe_rgb_hash()
            assert rgb_hash==v["rgb_sha256"]
            camera=agent.get_state().sensor_states["rgb"]
            assert np.allclose(agent.get_state().position, v["world_position"],atol=1e-6,rtol=0)
            assert np.allclose(camera.position,v["camera_position"],atol=1e-6,rtol=0)
            assert np.allclose(sem.q_wxyz(camera.rotation),v["camera_wxyz"],atol=1e-6,rtol=0)
            assert max(abs(v["camera_wxyz"][1]),abs(v["camera_wxyz"][3]))<1e-6
            assert abs(distance(agent.get_state().position)-v["legal_distance"])<1e-4
            assert hashlib.sha256(obs["depth"].tobytes()).hexdigest()==v["depth_sha256"]
            xy,heading=pose()
            c,s=np.cos(heading),np.sin(heading)
            goal=xy+np.array([[c,-s],[s,c]])@np.asarray(rel)
            old=selected(Path(idx["image_dir"])/"261.jpg")
            prior_xy=None if old is None else (500-np.array(old[:2])[::-1]-.5)/20
            delta=None if prior_xy is None else float(np.linalg.norm(prior_xy-goal))
            verified_reset=bool(delta is not None and delta>.1+np.sqrt(2)*.05)
            # Forced observing intervenes on the actuators only. Require a new native
            # PointNav goal, or explicitly label reset initialization as conditional.
            wrapper.reset()
            state=SimpleNamespace(_pointnav_policy=wrapper,_depth_image_shape=tuple(flat[pp+"depth_image_shape"]),
                  _pointnav_stop_radius=flat[pp+"pointnav_stop_radius"],_policy_info={},_stop_action=torch.tensor([[0]],device="cuda"),
                  _last_goal=prior_xy if verified_reset else goal+np.array([1.,0.]))
            last_distance=float("inf")
            near=0
            travelled=0.
            rows=[]
            t0=262+len(v["actions"])
            term="diagnostic_cap"
            for t in range(t0,min(t0+50,500)):
                xy,angle=pose()
                dist=float(np.linalg.norm(goal-xy))
                location=agent.get_state().position.copy()
                official=distance(location)
                if t>t0 and dist<2.:
                    near+=1
                state._num_steps=t
                if near>20:
                    action=None
                    dispatch="near_revoke"
                elif dist<1.:
                    action=0 if dist<=.6 or abs(dist-last_distance)<.1 else 1
                    dispatch="near_stop" if action==0 else "near_forward"
                else:
                    d=HabitatSimDepthSensor.get_observation(dp_sensor,{"depth":obs["depth"]})
                    state._observations_cache=dict(robot_xy=xy,robot_heading=angle,nav_depth=torch.from_numpy(d[None]).cuda())
                    with torch.inference_mode():
                        action=int(act(state,goal,stop=True).item())
                    dispatch="pointnav"
                rows.append(dict(t=t,action=action,mode=dispatch,cloud_goal_distance=dist,legal_distance=official,near_count=near,
                            previous_distance=None if not np.isfinite(last_distance) else last_distance,
                            position=location.tolist(),heading=angle,path_from_handoff=travelled))
                last_distance=dist
                if action in (None,0):
                    term="stop" if action==0 else "revoked"
                    break
                apply(agent,action,tilt)
                travelled+=float(np.linalg.norm(agent.get_state().position-location))
                obs=eng.get_sensor_observations()
            final=distance(agent.get_state().position)
            success=term=="stop" and final<limit
            total=prefix_m+v["path"]+travelled
            shortest=distance(p_start)
            result=dict(view=name,seed=0,observation_actions=v["actions"],rgb_sha256=rgb_hash,pose_registration="matched",
                        verified_native_goal_reset=verified_reset,prior_frontier_xy=None if prior_xy is None else prior_xy.tolist(),
                        prior_vs_target_delta_m=delta,perception_goal_local=rel,perception_goal_episode_xy=goal.tolist(),
                        handoff_t=t0,t_terminal=rows[-1]["t"],termination=term,stop=term=="stop",conditional_success=success,
                        terminal_legal_distance=final,threshold=limit,replay_prefix_path_m=prefix_m,observation_path_m=v["path"],
                        goal_navigation_path_m=travelled,full_path_m=total,shortest_m=shortest,
                        conditional_spl=shortest/max(total,shortest) if success else 0.,rows=rows)
            with (args.output/(name+".json")).open("x") as f:
                json.dump(result,f,indent=2,allow_nan=False)
            print(name,term,success,final,len(rows),flush=True)
            results.append({k:v for k,v in result.items() if k!="rows"})
    finally:
        eng.close()
    out=dict(uid=uid,results=results,condition="First detection accepted, seed-0 fixed perceptual point, fresh PointNav, no global interruptions, goal refresh or Qwen. Ground truth used for scoring only.",
             source=geo.checksum(Path(__file__)),policy=PINNED,weight=WEIGHT,dataset_sha256=dsha,config=config,
             gpu=os.getenv("CUDA_VISIBLE_DEVICES"),gate_only_source=None if not args.gate_only else geo.checksum(args.gate_only),
             perception_sha256=geo.checksum(args.run/"perception/results.json"),views_sha256=geo.checksum(args.run/"views/views.json"))
    with (args.output/"summary.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
