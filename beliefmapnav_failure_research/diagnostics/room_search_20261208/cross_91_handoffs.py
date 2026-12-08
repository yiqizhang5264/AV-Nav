"""Cross the policy and scan handoff poses with both measured toilet target points under frozen PointNav."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def sha(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    root=a.root
    exp=root/"experiments"
    deployed=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    hist=json.loads((exp/"aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    sys.path[:]=[str(deployed),str(root/"checkout/beliefmapnav_failure_research/scripts"),*[s for s in hist if s]]
    import cv2
    import habitat_sim as hs
    import numpy as np
    import torch
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff,quaternion_rotate_vector
    from replay_blacklist_pointnav import original_method,PINNED,WEIGHT
    from replay_full_opportunities import run_config,check_start
    from restore_native_sensor_snapshot import apply
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy

    a.out.mkdir(parents=True,exist_ok=False)
    uid="p53SfW6mjZe:91"
    lineage_path=exp/"room_lineage_91_01/lineage.json"
    lineage=json.loads(lineage_path.read_text())
    fork=Path(lineage["fork_path"])
    factual=[r for r in map(json.loads,fork.read_text().splitlines()) if r["event"]=="action"]
    assert len(factual)==500 and [x["t"] for x in factual]==list(range(500)) and geo.checksum(fork)==lineage["fork_sha"]
    epoch,=lineage["epochs"]
    assert epoch["start"]==415 and epoch["end"]==499 and epoch["matches_unique_ids"]==[202]
    paths=exp/"room_route_yaw_target_01"
    cand=json.loads((paths/"candidate.json").read_text())
    route=json.loads((paths/"route.json").read_text())
    assert cand["t"]==420 and json.loads((paths/"verification.json").read_text())["decision"]=="yes"
    scan_expected=json.loads((exp/"room_route_yaw_navigation_01.json").read_text())
    physical_expected={r["t"]:r for r in lineage["trace"]}
    goals={"a":np.asarray(epoch["aim"],dtype=np.float64),"b":np.asarray(cand["trials"][0]["aim_xy"],dtype=np.float64)}
    assert all(np.array_equal(goals["a"],r["aim"]) for r in factual[415:])
    assert all(np.array_equal(goals["b"],r["aim_xy"]) and r["selected_point_pixels"][0]["observed_instance_id"]==202 for r in cand["trials"])
    row=next(v for v in geo.read_csv(root/"data/episode_master_index.csv") if v["episode_uid"]==uid)
    run,flat,cfg_id=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,groups,dsha=geo.episode_geometry(row,run)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    dp="habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    params={k[len(dp):]:v for k,v in flat.items() if k.startswith(dp)}
    dep=hs.CameraSensorSpec()
    dep.uuid,dep.sensor_type,dep.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    dep.resolution,dep.position,dep.orientation,dep.hfov=[params["height"],params["width"]],params["position"],params["orientation"],params["hfov"]
    cfg.agents[0].sensor_specifications=specs+[dep]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    ag=eng.get_agent(0)
    pfx="habitat_baselines.rl.policy."
    weights=deployed/flat[pfx+"pointnav_policy_path"]
    for code,digest in PINNED.items():assert geo.checksum(deployed/code)==digest
    assert geo.checksum(weights)==WEIGHT and hs.__version__.split("+")[0]=="0.2.5"
    method=original_method(deployed,torch,np)
    q0=quaternion_from_coeff(ep["start_rotation"])
    depth_sensor=SimpleNamespace(uuid="depth",min_depth_value=params["min_depth"],max_depth_value=params["max_depth"],normalize_depth=params["normalize_depth"])
    legal=geo.distance_query(hs,eng.pathfinder,np.concatenate([g[2] for g in groups]))
    success_threshold=flat["habitat.task.measurements.success.success_distance"]
    orig=geo.read_actions(row)
    prefixes={"A":[r["applied"] for r in factual[:415]],"B":orig[:route["t"]]+[s["action"] for s in route["arms"]["alternative"]["steps"]]}
    assert [len(v) for v in prefixes.values()]==[415,420]
    priors={"A":np.array(factual[414]["aim"]),"B":np.array(route["arms"]["alternative"]["policy_xy"])}
    def pose():
        pos=ag.get_state().position.copy()
        st=ag.get_state()
        local=quaternion_rotate_vector(q0.inverse(),pos-np.asarray(ep["start_position"],dtype=np.float32)).astype(np.float32)
        h=float(HeadingSensor._quat_to_xy_heading(None,st.rotation.inverse()*q0)[0])
        return pos,np.array([-local[2],-local[0]]),h
    results={}
    try:
        for origin,goalname in [("A","a"),("A","b"),("B","a"),("B","b")]:
            target=goals[goalname]
            prefix=prefixes[origin]
            onset=len(prefix)
            assert max(check_start(eng,ep))<1e-5
            pos=ag.get_state().position.copy()
            start_legal=legal(pos)
            prefix_m=0.
            for cmd in prefix:
                apply(ag,cmd,tilt)
                new=ag.get_state().position.copy()
                prefix_m+=float(np.linalg.norm(new-pos));pos=new
            obs=eng.get_sensor_observations()
            rgb_sha=sha(obs["rgb"][:,:,:3])
            d=HabitatSimDepthSensor.get_observation(depth_sensor,{"depth":obs["depth"]})
            dep_sha=sha(d)
            if origin=="A":
                assert rgb_sha==factual[415]["rgb_sha256"] and dep_sha==factual[415]["depth_sha256"]
                assert np.allclose(pose()[1],factual[415]["robot_xy"],atol=2e-5,rtol=0)
            else:
                with np.load(paths/"obs.npz") as expected:
                    assert np.array_equal(expected["rgb"],obs["rgb"][:,:,:3]) and np.array_equal(expected["depth"],obs["depth"]) and np.array_equal(expected["labels"],obs["semantic"])
            shift=float(np.linalg.norm(target-priors[origin]))
            assert shift>.1
            wrapper=WrappedPointNavResNetPolicy(str(weights))
            policy=SimpleNamespace(_pointnav_policy=wrapper,_last_goal=priors[origin].copy(),_depth_image_shape=tuple(flat[pfx+"depth_image_shape"]),
                    _pointnav_stop_radius=flat[pfx+"pointnav_stop_radius"],_policy_info={},_stop_action=torch.tensor([[0]],device="cuda"))
            near=0;last=float("inf");travel=0.;trace=[];measure={}; reason="budget"
            limit=85 if origin+goalname=="Aa" else 80
            for k in range(limit):
                t=onset+k
                pos,xy,angle=pose()
                rho=float(np.linalg.norm(xy-target))
                distance=legal(pos)
                if k>0 and rho<2.:near+=1
                if near>20:
                    action=None; reason="candidate_revoked"
                elif rho<1.:
                    action=0 if rho<=.6 or abs(rho-last)<.1 else 1
                    reason="near_stop" if action==0 else "near_forward"
                else:
                    observation=eng.get_sensor_observations()
                    d=HabitatSimDepthSensor.get_observation(depth_sensor,{"depth":observation["depth"]})
                    policy._num_steps=t
                    policy._observations_cache=dict(robot_xy=xy,robot_heading=angle,nav_depth=torch.from_numpy(d[None]).cuda())
                    with torch.inference_mode():action=int(method(policy,target,stop=True).item())
                    reason="network_stop" if action==0 else "pointnav"
                last=rho
                one=dict(t=t,k=k,xyz=pos.tolist(),xy=xy.tolist(),heading=angle,rho_m=rho,distance_to_legal_m=distance,
                         count=near,action=action,dispatch=reason)
                if origin+goalname=="Aa":
                    sample=eng.get_sensor_observations()
                    d=HabitatSimDepthSensor.get_observation(depth_sensor,{"depth":sample["depth"]})
                    one.update(matches_recorded_action=action==factual[t]["applied"],matches_rgb=sha(sample["rgb"][:,:,:3])==factual[t]["rgb_sha256"],
                               matches_depth=sha(d)==factual[t]["depth_sha256"],legal_difference=abs(distance-physical_expected[t]["pre_legal_m"]))
                if origin+goalname=="Bb" and k<len(scan_expected["native_actions"]):
                    s=scan_expected["native_actions"][k]
                    one.update(matches_recorded_action=action==s["action"],legal_difference=abs(distance-s["legal_m"]))
                trace.append(one)
                if action not in [None,0]:
                    collision=ag.act(action)
                    after=ag.get_state().position.copy()
                    delta=float(np.linalg.norm(after-pos))
                    travel+=delta
                    one.update(collided=bool(collision),translated_m=delta)
                if action in (None,0) or k+1==80 or k+1==limit:
                    pos2,xy2,_=pose()
                    dist2=legal(pos2)
                    ok=action==0 and dist2<success_threshold
                    summary=dict(executed=k+1,status=reason if action in [None,0] else "horizon",end_t=t,
                                 success=ok,final_legal_m=dist2,final_target_m=float(np.linalg.norm(xy2-target)),local_path_m=travel,
                                 minimum_legal_m=min([x["distance_to_legal_m"] for x in trace]+[dist2]),
                                 minimum_target_m=min([x["rho_m"] for x in trace]+[float(np.linalg.norm(xy2-target))]),
                                 hypothetical_full_spl=start_legal/max(start_legal,prefix_m+travel) if ok else 0.)
                    if k+1<=80:measure["80"]=summary
                    if k+1==85:measure["85"]=summary
                if action in (None,0):break
            result=dict(pose=origin,target=goalname,prior=priors[origin].tolist(),goal_xy=target.tolist(),reset_delta_m=shift,
                        onset_rgb=rgb_sha,onset_depth=dep_sha,prefix_path_m=prefix_m,pose_sha=hashlib.sha256(bytes(prefix)).hexdigest(),
                        measure=measure,trace=trace)
            results[origin+goalname]=result
            print(origin+goalname,measure,flush=True)
    finally:eng.close()
    def difference(first,second):
        a,b=results[first]["trace"],results[second]["trace"]
        return next((x["k"] for x,y in zip(a,b) if x["action"]!=y["action"]),None)
    aa=results["Aa"]["trace"];bb=results["Bb"]["trace"]
    p1=aa[0];p2=bb[0]
    out=dict(uid=uid,source_lineage=geo.checksum(lineage_path),source_fork=geo.checksum(fork),
             source_candidate=geo.checksum(paths/"candidate.json"),source_prior_B=geo.checksum(exp/"room_route_yaw_navigation_01.json"),
             script_sha=geo.checksum(Path(__file__)),policy_hashes=PINNED,weight_sha=WEIGHT,config=cfg_id,dataset_sha=dsha,
             gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),targets_separation_m=float(np.linalg.norm(goals["a"]-goals["b"])),
             start_planar_separation_m=float(np.linalg.norm(np.subtract(p1["xy"],p2["xy"]))),
             signed_yaw_change_A_to_B_deg=float(np.degrees(np.arctan2(np.sin(p2["heading"]-p1["heading"]),np.cos(p2["heading"]-p1["heading"])))),
             A_a_action_matches=sum(x["matches_recorded_action"] for x in aa),A_a_rgb_matches=sum(x["matches_rgb"] for x in aa),
             A_a_depth_matches=sum(x["matches_depth"] for x in aa),A_a_max_legal_error_m=max(x["legal_difference"] for x in aa),
             B_b_action_matches=sum(x.get("matches_recorded_action",False) for x in bb),B_b_expected_steps=len(scan_expected["native_actions"]),
             same_pose_first_changed_action_after_switching_target={"A":difference("Aa","Ab"),"B":difference("Ba","Bb")},cells=results)
    with (a.out/"result.json").open("x") as f:json.dump(out,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
