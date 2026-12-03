"""Restore the body and three native cameras twice, then replay three recorded actions on llvmpipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from audit_matched_handoff_appearance import gl_renderer
from build_episode_index import checksum
from compare_closed_loop_suffix import arm
import probe_action_geometry as geo
import probe_habitat_motion as motion
import probe_semantic_windows as sem
from verify_native_motion_restore import frame


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def body_and_cameras(agent):
    position, rotation = frame(agent)
    result = dict(body_xyz=position.tolist(), body_xyzw=rotation.tolist(), cameras={})
    world=agent.get_state().sensor_states
    for key,sensor in sorted(agent._sensors.items()):
        local=sensor.node
        q=local.rotation
        wq=world[key].rotation
        result["cameras"][key]=dict(local_xyz=list(local.translation),local_xyzw=[*q.vector,q.scalar],
            world_xyz=world[key].position.tolist(),world_xyzw=[wq.x,wq.y,wq.z,wq.w])
    return result


def restore(agent, snapshot):
    import magnum as mn
    state=agent.get_state()
    state.position=np.asarray(snapshot["body_xyz"],dtype=np.float32)
    state.rotation=np.asarray(snapshot["body_xyzw"],dtype=np.float64)
    state.sensor_states={}
    agent.set_state(state)
    for key,values in snapshot["cameras"].items():
        node=agent._sensors[key].node
        node.translation=mn.Vector3(*values["local_xyz"])
        x,y,z,w=values["local_xyzw"]
        node.rotation=mn.Quaternion(mn.Vector3(x,y,z),w)


def apply(agent, action, tilt):
    if action in (1,2,3):
        agent.act(action)
    elif action in tilt:
        import magnum as mn
        delta=mn.Quaternion.rotation(mn.Deg(tilt[action]),mn.Vector3.x_axis())
        for sensor in agent._sensors.values():
            sensor.node.rotation=sensor.node.rotation*delta
    else:
        raise ValueError("Unexpected motion command in the sampled prefix")


def sample(sim, actions, tilt):
    agent=sim.get_agent(0)
    values,states=[],[]
    for i in range(len(actions)+1):
        obs=sim.get_sensor_observations()
        values.append(dict(rgb=obs["rgb"][:,:,:3].copy(),depth=obs["depth"].copy(),semantic=obs["semantic"].copy()))
        states.append(body_and_cameras(agent))
        if i<len(actions):
            apply(agent,actions[i],tilt)
    return values,states


def compare(reference, restored):
    report=[]
    for a,b in zip(reference,restored):
        frame_stats={}
        for field in ("rgb","depth","semantic"):
            x,y=a[field],b[field]
            if x.shape!=y.shape or x.dtype!=y.dtype:
                raise ValueError("Sensor shape or dtype changed on restore")
            diff=np.any(x!=y,axis=2) if x.ndim==3 else x!=y
            frame_stats[field]=dict(bitwise_equal=fingerprint(x)==fingerprint(y),
                different_pixels=int(diff.sum()),max_difference=float(np.max(np.abs(x.astype(np.float64)-y))))
        report.append(frame_stats)
    return report


def audit(root, out):
    import habitat_sim as hs
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or os.environ.get("LIBGL_ALWAYS_SOFTWARE")!="1":
        raise RuntimeError("Requires an isolated CPU renderer")
    e=root/"experiments/blacklist_closed_loop_20261203_01/arms/ep83_control"
    obs,metadata=arm(e)
    t=metadata["gate"]
    uid=metadata["uid"]
    rows={r["episode_uid"]:r for r in geo.read_csv(root/"data/episode_master_index.csv")}
    row=rows[uid]
    archived=json.loads((e/"selected.json").read_text())
    if Path(hs.__file__).resolve()!=Path(archived["package_origins"]["habitat_sim"]).resolve():
        raise ValueError("Different native simulator")
    original_log=Path(row["provenance_path"]).with_name("stderr.log")
    run=geo.settings(original_log)
    flat,block=geo.extract_config(original_log)
    fresh_flat,_=geo.extract_config(e/"stderr.log")
    keys=[k for k in flat if k.startswith("habitat.simulator.agents.main_agent.sim_sensors.") or
          k.startswith("habitat.task.actions.") or k in ("habitat.simulator.forward_step_size","habitat.simulator.turn_angle")]
    if any(flat[k]!=fresh_flat.get(k) for k in keys):
        raise ValueError("Fresh worker sensor or motion configuration differs")
    ep,mesh,key,_,dataset_sha=geo.episode_geometry(row,run)
    if dataset_sha!=archived["dataset_sha256"] or key!=archived["goals_key"] or block["extracted_block_sha256"]!=archived["config_block_sha256"]:
        raise ValueError("Different episode, goals or configuration")
    specs,camera,tilt=sem.camera_and_actions(hs,flat)
    prefix="habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    dep={k[len(prefix):]:v for k,v in flat.items() if k.startswith(prefix)}
    if any(dep[k]!=camera[k] for k in ("height","width","hfov","position","orientation","sensor_subtype","noise_model","noise_model_kwargs")):
        raise ValueError("Depth optics differ from RGB")
    depth=hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution=[dep["height"],dep["width"]]
    depth.position,depth.orientation,depth.hfov=dep["position"],dep["orientation"],dep["hfov"]
    def engine():
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
        cfg.sim_cfg.gpu_device_id=-1
        cfg.agents[0].sensor_specifications=[*specs,depth]
        return hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    commands=[r["action"] for r in obs]
    after=commands[t:t+3]
    state_file=out/"sensor_pose.json"
    sim=engine()
    try:
        renderer=gl_renderer()
        agent=sim.get_agent(0);start=agent.get_state()
        start.position,start.rotation,start.sensor_states=ep["start_position"],ep["start_rotation"],{}
        agent.set_state(start,True)
        for action in commands[:t]:
            apply(agent,action,tilt)
        with state_file.open("x",encoding="utf-8") as f:
            json.dump(body_and_cameras(agent),f,indent=2,allow_nan=False);f.write("\n")
        reference,ref_states=sample(sim,after,tilt)
    finally:
        sim.close()
    replicas=[]
    for _ in range(2):
        sim=engine()
        try:
            if gl_renderer()!=renderer: raise RuntimeError("Renderer changed")
            restore(sim.get_agent(0),json.loads(state_file.read_text()))
            arrays,states=sample(sim,after,tilt)
            replicas.append(dict(per_frame=compare(reference,arrays),pose_equal=[a==b for a,b in zip(states,ref_states)],
                                 sha256=[{k:fingerprint(v) for k,v in x.items()} for x in arrays]))
        finally:
            sim.close()
    geo_ref=root/"diagnostics/blacklist_next_view_01/view83.json"
    depth_ref=root/"diagnostics/blacklist_pointnav_01/pn83.json"
    gpu=json.loads(geo_ref.read_text())
    net=json.loads(depth_ref.read_text())
    gpu_flat,gpu_cfg=geo.extract_config(root/"experiments/aa_wave1_20261203_01/paired_02/ep83_L/stderr.log")
    if any(flat[k]!=gpu_flat.get(k) for k in keys):
        raise ValueError("GPU archive camera or action settings differ")
    if any(s["uid"]!=uid or s["t"]!=t for s in (gpu,net)) or gpu["sha256"]["dataset"]!=dataset_sha or gpu["sha256"]["config"]!=gpu_cfg["extracted_block_sha256"]:
        raise ValueError("Archived sensor comparison uses a different episode, configuration or gate")
    if commands[:t] and hashlib.sha256(bytes(commands[:t])).hexdigest()!=gpu["source_action_prefix_sha256"]:
        raise ValueError("Archived GPU comparison uses a different action prefix")
    comp={}
    for old in gpu["branches"]["factual"]["frames"]:
        now=reference[old["t"]-t]
        comp[old["t"]]=dict(rgb_bytes_equal=fingerprint(now["rgb"])==old["rgb_sha256"],
            semantic_bytes_equal=fingerprint(now["semantic"])==old["semantic_sha256"],
            cpu_219=int((now["semantic"]==219).sum()),gpu_219=old["instance_pixels"]["219"])
    before=reference[0]["depth"]
    norm=(np.clip(before,dep["min_depth"],dep["max_depth"])-dep["min_depth"])/(dep["max_depth"]-dep["min_depth"])
    expected=next(x for x in net["frame_checks"] if x["t"]==t)
    comp[t]["normalized_depth_bytes_equal"]=fingerprint(norm)==expected["normalized_depth_sha256"]
    ts=list(range(t,t+len(reference)))
    originals={i:sem.archived_panel(cv2,Path(row["image_dir"])/(str(i)+".jpg"),camera) for i in ts}
    registration=sem.compare_window(cv2,ts,originals,{i:reference[i-t]["rgb"] for i in ts})
    out_data=dict(uid=uid,onset=t,suffix_actions=after,times=ts,renderer=renderer,
        sources=dict(software_selector=checksum(root/"scripts/mesa_software_device.c"),script=checksum(Path(__file__)),
                     episode=archived["episode_sha256"],native_path=hs.__file__,dataset=dataset_sha,config=block["extracted_block_sha256"],
                     observer=metadata["observer_sha256"],saved_pose=checksum(state_file),gpu_view=checksum(geo_ref),gpu_depth=checksum(depth_ref),gpu_config=gpu_cfg["extracted_block_sha256"]),
        reference=[{k:dict(raw_sha256=fingerprint(v),shape=list(v.shape),dtype=v.dtype.str) for k,v in x.items()} for x in reference],
        independent_restorations=replicas,gpu_archive_comparisons=comp,
        independently_restored_ledgers_equal=replicas[0]["sha256"]==replicas[1]["sha256"],
        jpeg_registration={i:dict(sha256=x["sha256"],aligned=x["aligned"],mae=x["masked_errors"]["mae"],p95=x["masked_errors"]["p95"])
                           for i,x in registration.items()},
        scope="Pose and three camera outputs for a fixed action prefix in the same static scene. "
              "The archive comparison uses a different renderer. No policy, mapping, service or RNG checkpoint was restored.")
    with (out/"result.json").open("x",encoding="utf-8") as f:
        json.dump(out_data,f,indent=2,allow_nan=False);f.write("\n")
    return out_data


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    result=audit(a.root.resolve(),a.out)
    print([v["pose_equal"] for v in result["independent_restorations"]], result["gpu_archive_comparisons"])

