"""Run the deployed depth-only local controller toward an actual alternative frontier in two episodes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("oracle",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    root=a.root
    deployed=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    hist=json.loads((root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    sys.path[:]=[str(deployed),str(root/"checkout/beliefmapnav_failure_research/scripts"),str(root/"named_review_20261207/scripts"),*[s for s in hist if s]]
    import cv2
    import habitat_sim as hs
    import numpy as np
    import torch
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff,quaternion_rotate_vector
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from restore_native_sensor_snapshot import apply
    from replay_full_opportunities import check_start,run_config
    from replay_blacklist_pointnav import original_method,PINNED,WEIGHT
    from panel_checks import circles

    cases=[("p53SfW6mjZe:50",386,[-5.775,7.725]),("p53SfW6mjZe:91",317,[-6.625,4.225])]
    idx={r["episode_uid"]:r for r in geo.read_csv(root/"data/episode_master_index.csv")}
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    assert hs.__version__.split("+")[0]=="0.2.5"
    for fn,expected in PINNED.items():assert geo.checksum(deployed/fn)==expected
    act=original_method(deployed,torch,np)
    for uid,t,aim in cases:
        row=idx[uid]
        run,flat,config=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep,mesh,key,groups,checksum=geo.episode_geometry(row,run)
        oracle_src=a.oracle/(uid.replace(":","_")+".json")
        reference=json.loads(oracle_src.read_text())
        assert reference["uid"]==uid and reference["t"]==t and reference["dataset_sha256"]==checksum
        target=np.array(aim,dtype=np.float64)
        assert np.allclose(reference["arms"]["alternative"]["policy_xy"],target,rtol=0,atol=1e-9)
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        specs,cam,tilt=sem.camera_and_actions(hs,flat)
        dp="habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
        props={k[len(dp):]:v for k,v in flat.items() if k.startswith(dp)}
        depth=hs.CameraSensorSpec()
        depth.uuid,depth.sensor_type,depth.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
        depth.resolution,depth.position,depth.orientation,depth.hfov=[props["height"],props["width"]],props["position"],props["orientation"],props["hfov"]
        cfg.agents[0].sensor_specifications=specs+[depth]
        cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
        cfg.sim_cfg.gpu_device_id=0
        eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        dsensor=SimpleNamespace(uuid="depth",min_depth_value=props["min_depth"],max_depth_value=props["max_depth"],normalize_depth=props["normalize_depth"])
        ag=eng.get_agent(0)
        qstart=quaternion_from_coeff(ep["start_rotation"])
        goal_ids=[v["semantic_id"] for v in reference["goals"]]
        distance=geo.distance_query(hs,eng.pathfinder,np.concatenate([g[2] for g in groups]))
        actions=geo.read_actions(row)
        policy="habitat_baselines.rl.policy."
        weights=deployed/flat[policy+"pointnav_policy_path"]
        assert geo.checksum(weights)==WEIGHT
        model=WrappedPointNavResNetPolicy(str(weights))
        method_state=SimpleNamespace(_pointnav_policy=model,_depth_image_shape=tuple(flat[policy+"depth_image_shape"]),
                          _pointnav_stop_radius=flat[policy+"pointnav_stop_radius"],_policy_info={},
                          _stop_action=torch.tensor([[0]],device="cuda"))
        try:
            assert max(check_start(eng,ep))<=1e-5
            for action in actions[:t]:
                apply(ag,action,tilt)
            onset=eng.get_sensor_observations()
            assert reference["root_rgb_sha"]==hashlib.sha256(np.ascontiguousarray(onset["rgb"])).hexdigest()
            assert reference["root_labels_sha"]==hashlib.sha256(np.ascontiguousarray(onset["semantic"])).hexdigest()
            assert reference["photo"]["absolute_match_passed"]
            prev=cv2.imread(str(Path(row["image_dir"])/f"{t-1}.jpg"))
            xy1,c1=circles(prev[:,2333:3333])
            xy2,c2=circles(prev[:,3383:4383])
            assert min(c1,c2)>=.85 and np.linalg.norm(np.subtract(xy1,xy2))<=1.5
            prior=(500-np.asarray(xy1)[::-1]-.5)/20
            shift=float(np.linalg.norm(target-prior))
            assert shift>.1+np.linalg.norm([.05,.05])
            method_state._last_goal=prior.copy()
            rows=[]
            total=0.
            for step in range(t,len(actions)+1):
                obs=onset if step==t else eng.get_sensor_observations()
                pose=ag.get_state()
                local=quaternion_rotate_vector(qstart.inverse(),pose.position-np.asarray(ep["start_position"],dtype=np.float32))
                xy=np.array([-local[2],-local[0]],dtype=np.float32)
                heading=float(HeadingSensor._quat_to_xy_heading(None,pose.rotation.inverse()*qstart)[0])
                rho=float(np.linalg.norm(target-xy))
                pixels={sid:int((obs["semantic"]==sid).sum()) for sid in goal_ids}
                rowdata=dict(step=step,xy=xy.tolist(),heading=heading,frontier_m=rho,
                             legal_m=distance(pose.position),legal_pixels=sum(pixels.values()),
                             legal_instance_pixels={k:v for k,v in pixels.items() if v},path_m=total)
                rows.append(rowdata)
                if rho<=.5:
                    end="frontier_within_0.5m"
                    break
                if step==len(actions):
                    end="original_budget"
                    break
                d=HabitatSimDepthSensor.get_observation(dsensor,{"depth":obs["depth"]})
                method_state._num_steps=step
                method_state._observations_cache=dict(robot_xy=xy,robot_heading=heading,nav_depth=torch.from_numpy(d[None]).cuda())
                with torch.inference_mode():
                    action=int(act(method_state,target,stop=False).item())
                rowdata["action"]=action
                if action==0:
                    end="network_stop"
                    break
                collision=ag.act(action)
                dist=float(np.linalg.norm(ag.get_state().position-pose.position))
                rowdata.update(collided=bool(collision),translated_m=dist)
                total+=dist
            s=[x for x in rows if "action" in x]
            positives=[x for x in rows if x["legal_pixels"]>0]
            best=max(rows,key=lambda x:x["legal_pixels"])
            result=dict(uid=uid,t=t,prior_selected_xy=prior.tolist(),target_xy=aim,reset_delta_m=shift,
                        panel_scores=[c1,c2],image_sha=reference["source_sha256"],replay_rgb_sha=reference["root_rgb_sha"],
                        photo_gate=reference["photo"]["absolute_match_passed"],unique_frame=reference["photo"]["aligned"],
                        source=reference["source"],dataset_sha=checksum,config=config,pointnav_weight_sha=WEIGHT,
                        controller=PINNED,oracle_reference_sha=geo.checksum(oracle_src),script_sha=geo.checksum(Path(__file__)),
                        end=end,end_step=rows[-1]["step"],remaining_actions=500-rows[-1]["step"]-(end=="network_stop"),
                        nav_calls=len(s),path_m=total,initial_frontier_m=rows[0]["frontier_m"],
                        final_frontier_m=rows[-1]["frontier_m"],minimum_frontier_m=min(x["frontier_m"] for x in rows),
                        final_legal_m=rows[-1]["legal_m"],minimum_legal_m=min(x["legal_m"] for x in rows),
                        registered_original_action=actions[t],first_branch_action=rows[0].get("action"),
                        first_legal_pixel_step=positives[0]["step"] if positives else None,
                        positive_steps=len(positives),peak_pixels=best["legal_pixels"],peak_step=best["step"] if positives else None,
                        action_counts=Counter(x["action"] for x in s),forward_collisions=sum(x.get("collided",False) for x in s if x["action"]==1),
                        forward_less_than_1cm=sum(x["translated_m"]<.01 for x in s if x["action"]==1),
                        trace=rows)
            with (a.out/(uid.replace(":","_")+".json")).open("x") as f:
                json.dump(result,f,indent=2)
            print(uid,end,rows[-1]["step"],result["final_frontier_m"],result["peak_pixels"],flush=True)
        finally:
            eng.close()


if __name__=="__main__":
    main()
