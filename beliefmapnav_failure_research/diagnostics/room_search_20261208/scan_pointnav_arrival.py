"""Twelve body-relative yaw samples at the exact recorded PointNav arrival, with no translations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["root","arrivals","out"]:
        p.add_argument(k,type=Path)
    a=p.parse_args()
    hist=json.loads((a.root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    sys.path[:] = [str(a.root/"checkout/beliefmapnav_failure_research/scripts"),*[s for s in hist if s]]
    import cv2
    import habitat_sim as hs
    import numpy as np
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff,quaternion_rotate_vector
    from restore_native_sensor_snapshot import apply
    from replay_full_opportunities import check_start,run_config

    assert hs.__version__.split("+")[0]=="0.2.5"
    idx={r["episode_uid"]:r for r in geo.read_csv(a.root/"data/episode_master_index.csv")}
    a.out.mkdir(exist_ok=False,parents=True)
    frames=a.out/"frames"
    frames.mkdir()
    for n in [91,50]:
        uid=f"p53SfW6mjZe:{n}"
        arrival_file=a.arrivals/(uid.replace(":","_")+".json")
        previous=json.loads(arrival_file.read_text())
        assert previous["end"]=="frontier_within_0.5m" and previous["remaining_actions"]>=11
        starts=previous["trace"][0]
        final=previous["trace"][-1]
        row=idx[uid]
        run,flat,cfgid=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep,mesh,key,groups,checksum=geo.episode_geometry(row,run)
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        assert flat["habitat.simulator.turn_angle"]==30
        specs,cam,tilt=sem.camera_and_actions(hs,flat)
        dp="habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
        ds={k[len(dp):]:v for k,v in flat.items() if k.startswith(dp)}
        dep=hs.CameraSensorSpec()
        dep.uuid,dep.sensor_type,dep.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
        dep.resolution,dep.position,dep.orientation,dep.hfov=[ds["height"],ds["width"]],ds["position"],ds["orientation"],ds["hfov"]
        cfg.agents[0].sensor_specifications=specs+[dep]
        cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
        cfg.sim_cfg.gpu_device_id=0
        eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        ag=eng.get_agent(0)
        start=quaternion_from_coeff(ep["start_rotation"])
        actions=geo.read_actions(row)
        def pose():
            p=ag.get_state()
            local=quaternion_rotate_vector(start.inverse(),p.position-np.array(ep["start_position"],dtype=np.float32))
            xy=np.array([-local[2],-local[0]])
            hd=float(HeadingSensor._quat_to_xy_heading(None,p.rotation.inverse()*start)[0])
            return p.position.copy(),xy,hd
        table=sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt")))
        goals=[g for g in geo.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][key] if g["view_points"]]
        mapping=sem.goal_mapping(eng.semantic_scene,table,goals,"toilet")
        assert mapping["aligned"] and previous["dataset_sha"]==checksum
        ids=[r["semantic_id"] for r in mapping["goals"]]
        def replay():
            assert max(check_start(eng,ep))<=1e-5
            for act in actions[:previous["t"]]:apply(ag,act,tilt)
            obs=eng.get_sensor_observations()
            assert hashlib.sha256(np.ascontiguousarray(obs["rgb"])).hexdigest()==previous["replay_rgb_sha"]
            for s in previous["trace"]:
                _,xy,h=pose()
                assert np.max(np.abs(xy-np.asarray(s["xy"])))<=2e-5 and abs(h-s["heading"])<=2e-5
                if "action" in s:apply(ag,s["action"],tilt)
        try:
            frameset=[]
            for repeat in range(2):
                replay()
                orig,xy,h0=pose()
                for k in range(12):
                    if k:ag.act(2)
                    obs=eng.get_sensor_observations()
                    rgb=np.ascontiguousarray(obs["rgb"][:,:,:3])
                    label=obs["semantic"]
                    native_depth=obs["depth"]
                    pos,xy,h=pose()
                    assert np.linalg.norm(pos-orig)<1e-6
                    delta=np.arctan2(np.sin(h-h0-k*np.pi/6),np.cos(h-h0-k*np.pi/6))
                    assert abs(delta)<1e-5
                    positive={sid:int((label==sid).sum()) for sid in ids}
                    positive={sid:px for sid,px in positive.items() if px}
                    digests={name:hashlib.sha256(np.ascontiguousarray(data)).hexdigest() for name,data in [("rgb",rgb),("semantic",label),("depth",native_depth)]}
                    if repeat:
                        assert frameset[k]["sha256"]==digests
                        continue
                    stem=f"{n}_{k:02d}"
                    for suffix,img in [(".png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)),("_mask.png",np.where(np.isin(label,ids),label,0).astype(np.uint16))]:
                        assert cv2.imwrite(str(frames/(stem+suffix)),img)
                    if sum(positive.values())>=100:
                        np.savez_compressed(frames/(stem+"_depth.npz"),depth=native_depth)
                    frameset.append(dict(k=k,left_degrees=k*30,t=previous["end_step"]+k,stem=stem,heading=h,xyz=pos.tolist(),xy=xy.tolist(),
                                         remaining_before_action=len(actions)-previous["end_step"]-k,pixels=sum(positive.values()),
                                         positives=positive,body_shift_m=float(np.linalg.norm(pos-orig)),sha256=digests))
            assert frameset[0]["pixels"]==final["legal_pixels"]
            rec=dict(uid=uid,source_pointnav=str(arrival_file),source_sha256=geo.checksum(arrival_file),
                     script_sha=geo.checksum(Path(__file__)),onset_t=previous["end_step"],exposure_t=previous["t"],
                     geometry_depth_params=ds,config=cfgid,goal_mapping=mapping,threshold_pixels=100,
                     original_xy=final["xy"],original_heading=final["heading"],repeated_rgb_depth_semantics_identical=True,
                     cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),remaining_after_scan=len(actions)-previous["end_step"]-11,
                     original_legal_distance_m=final["legal_m"],rows=frameset)
            with (a.out/(uid.replace(":","_")+".json")).open("x") as f:json.dump(rec,f,indent=2)
            print(uid,[s["pixels"] for s in frameset],flush=True)
        finally:
            eng.close()


if __name__=="__main__":
    main()
