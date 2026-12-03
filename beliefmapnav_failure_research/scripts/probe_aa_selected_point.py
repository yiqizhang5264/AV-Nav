"""Identify the pixel of one actually withdrawn v2 target by inverse ray and independent RGB-D forward projection."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import audit_aa_candidate_sources as lineage
import probe_aa_source_instances as sources
import probe_action_geometry as geo
import probe_habitat_motion as motion
import probe_semantic_windows as sem
from build_episode_index import checksum
from run_aa_sentinel import indexed


HASHES={"policy/habitat_policies.py":"b54171942fdcaf6e92cf9b40f54a89362bba38d13bfaf0db3eb7456978a859e5",
        "utils/geometry_utils.py":"3e7e65ed108bcb58b42aa88c17caeb8e5723f27c1443617e568cd706a38c13ea",
        "mapping/object_point_cloud_map.py":"28640b5c2193419cba994608d833a1f5e11d120c42642dd45d89edcf92e81066",
        "policy/base_objectnav_policy.py":"c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d"}


def read_functions(root):
    names={"xyz_yaw_pitch_roll_to_tf_matrix","transform_points","get_point_cloud"}
    ns={"np":np}
    for rel,digest in HASHES.items():
        f=root/rel
        if checksum(f)!=digest:
            raise ValueError(f"Point reconstruction source mismatch: {rel}")
        tree=ast.parse(f.read_bytes())
        tree.body=[s for s in tree.body if isinstance(s,ast.FunctionDef) and s.name in names]
        exec(compile(tree,str(f),"exec"),ns)
    return [ns[k] for k in ("xyz_yaw_pitch_roll_to_tf_matrix","get_point_cloud","transform_points")]


def inverse_matches(xyz, matrices, focal, mask, pixel_tol=0.01):
    h,w=mask.shape
    found=[]
    for degree,m in matrices:
        x,y,z=m[:3,:3].T@(xyz-m[:3,3])
        if x<=0:
            continue
        u,v=w//2-y*focal/x,h//2-z*focal/x
        col,row=int(np.rint(u)),int(np.rint(v))
        if (0<=row<h and 0<=col<w and mask[row,col] and
                max(abs(u-col),abs(v-row))<=pixel_tol):
            found.append(dict(pitch_deg=degree,u=col,v=row,fractional_uv=[float(u),float(v)],
                              integer_residual_px=max(abs(u-col),abs(v-row)),ray_forward_m=float(x)))
    return found


def forward_matches(xyz,matrices,mask,metric_depth,focal,cloud_fn,transform_fn,eps_m=2e-5):
    rows,cols=np.where(mask)
    local=cloud_fn(metric_depth,mask,focal,focal)
    found=[]
    for degree,m in matrices:
        points=transform_fn(m,local)
        if not len(points):
            continue
        residual=np.max(np.abs(points-xyz),axis=1)
        for i in np.flatnonzero(residual<=eps_m):
            found.append(dict(pitch_deg=degree,u=int(cols[i]),v=int(rows[i]),xyz=points[i].tolist(),
                             max_xyz_residual_m=float(residual[i])))
    return found


def mark_pixel(inverse,forward,raw,metric,labels,mask,depth_lo,depth_hi,table,legal,gates):
    failed=[k for k,ok in gates.items() if not ok]
    key=lambda r:(r["pitch_deg"],r["u"],r["v"])
    if len(inverse)!=1 or len(forward)!=1 or key(inverse[0])!=key(forward[0]):
        failed.append("no_unique_common_ray_and_depth_pixel")
    at=None
    if len(inverse)==1:
        pixel=inverse[0]
        u,v=pixel["u"],pixel["v"]
        value=float(raw[v,u])
        processed=float(metric[v,u])
        at=dict(u=u,v=v,raw_metric_depth_m=value if math.isfinite(value) else None,
                processed_metric_depth_m=processed if math.isfinite(processed) else None)
        if not bool(mask[v,u]) or not depth_lo<value<depth_hi or abs(value-processed)>2e-5:
            failed.append("raw_surface_depth_missing_clipped_or_changed")
        if abs(pixel["ray_forward_m"]-processed)>2e-5:
            failed.append("ray_depth_inconsistent")
    if failed:
        return dict(reasons=failed,pixel=at,semantic_id=None,legal_instance=None)
    sid=int(labels[at["v"],at["u"]])
    if sid<=0 or sid not in table:
        return dict(reasons=["unmapped_selected_pixel"],pixel=at,semantic_id=None,legal_instance=None)
    return dict(reasons=[],pixel=at,semantic_id=sid,semantic_category=table[sid]["category"],legal_instance=sid in legal)


def probe(root,arm,prior_path,gpu):
    from depth_camera_filtering import filter_depth
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff,quaternion_rotate_vector
    import cv2
    import habitat_sim as hs
    import inspect

    prior=json.loads(prior_path.read_text(encoding="utf-8"))
    uid=prior["uid"]
    if Path(prior["arm_directory"]).resolve()!=arm.resolve() or not prior["rendered"]:
        raise ValueError("Wrong previous sparse semantic run")
    trace=arm/"observer.jsonl"
    summary,records,_=lineage.analyse(trace,arm/"stdout.log",root/"diagnostics/module_events_02/timeline.jsonl.gz",[])
    closed=[a for a in summary["L_withdrawals"] if a["reason"]=="near_limit"]
    if summary["uid"]!=uid or prior["source_trace_sha256"]!=checksum(trace) or len(closed)!=1:
        raise ValueError("Expected exactly one near-limit withdrawal in this verified L trace")
    event=closed[0]
    if len(event["source_ids"])!=1 or event["proposed_z_range"][0]!=event["proposed_z_range"][1]:
        return dict(uid=uid,reasons=["ambiguous_selected_source_or_height"],event=event,semantic_id=None)
    sid=event["source_ids"][0]
    s=records[sid]
    t=s["step"]
    exact_2d=[r for r in prior["results"] if r["step"]==t and r["source_id"]==sid and not r["reasons"]]
    if len(exact_2d)!=1 or exact_2d[0]["mask_sha256"]!=s["mask"]["binary_sha256"]:
        raise ValueError("Source mask or original RGB image did not pass previous gates")
    selected=json.loads((arm/"selected.json").read_text())
    row=dict(indexed(root,uid),source_root=str(arm/"workspace"))
    stderr=arm/"stderr.log"
    run=geo.settings(stderr)
    flat,block=geo.extract_config(stderr)
    ep,mesh,goal_key,groups,dataset_sha=geo.episode_geometry(row,run)
    if (goal_key!=selected["goals_key"] or dataset_sha!=selected["dataset_sha256"] or
            block["extracted_block_sha256"]!=prior["L_config_block_sha256"]):
        raise ValueError("Source episode, goals or sensor configuration changed")
    views=np.concatenate([v for _,_,v in groups])
    goals=geo.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][goal_key]
    goals=[goals[i] for i,_,_ in groups]
    policyroot=arm/"workspace/vlfm"
    matrix_fn,cloud_fn,transform_fn=read_functions(policyroot)
    specs,camera,tilt=sem.camera_and_actions(hs,flat)
    pre="habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    depth={k[len(pre):]:v for k,v in flat.items() if k.startswith(pre)}
    for k in ("height","width","hfov","position","orientation","sensor_subtype","noise_model","noise_model_kwargs"):
        if depth[k]!=camera[k]:
            raise ValueError(f"Depth/colour optical models differ at {k}")
    if depth["type"]!="HabitatSimDepthSensor" or depth["normalize_depth"] is not True:
        raise ValueError("Unsupported source depth normalization")
    dep=hs.CameraSensorSpec()
    dep.uuid,dep.sensor_type,dep.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    dep.resolution=[depth["height"],depth["width"]]
    dep.position,dep.orientation,dep.hfov=depth["position"],depth["orientation"],depth["hfov"]
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=gpu
    cfg.agents[0].sensor_specifications=[*specs,dep]
    cfg=hs.Configuration(cfg.sim_cfg,cfg.agents)
    table_file=mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt"))
    if checksum(table_file)!=prior["table_sha256"]:
        raise ValueError("Changed scene semantic table")
    table=sem.semantic_table(table_file)
    obs=list(lineage.jsonl(trace))[1:]
    actions=[v["action"] for v in obs]
    if hashlib.sha256(bytes(actions)).hexdigest()!=prior["actual_L_action_sha256"]:
        raise ValueError("Actual L actions do not match the certified source run")
    rgb_sha=s["view"]["rgb_sha256"]
    labels,depths={},{}
    engine=hs.Simulator(cfg)
    try:
        mapping=sem.goal_mapping(engine.semantic_scene,table,goals,row["target_category"])
        rgb,_,frames,poses,distance=sem.observe(hs,engine,ep,actions,[t],views,tilt,retain_labels=labels,retain_depth=depths)
        endpoint=[distance(poses[-2]),distance(poses[-1])]
    finally:
        engine.close()
    frame=frames[t]
    sha=hashlib.sha256(np.ascontiguousarray(rgb[t]).view(np.uint8)).hexdigest()
    lo,hi=depth["min_depth"],depth["max_depth"]
    raw=depths[t]
    if raw.dtype!=np.float32 or raw.shape!=rgb[t].shape[:2] or labels[t].shape!=raw.shape:
        raise ValueError("Unexpected depth channel or pixel layout")
    normalized=(np.clip(raw,lo,hi)-lo)/(hi-lo)
    filtered=filter_depth(normalized.copy(),blur_type=None)
    would_infer_depth=bool(np.all(filtered==1))
    original_filtered=filtered.copy()
    filtered[filtered==0]=1
    metric=filtered*(hi-lo)+lo
    binary=sources.checked_mask(arm/"observer.jsonl.masks",s)
    erosion=int(flat["habitat_baselines.rl.policy.object_map_erosion_size"])
    eroded=cv2.erode(binary.astype(np.uint8)*255,None,iterations=erosion)>0
    # Habitat-Lab's actual episodic compass computation and float32 GPS sensor output.
    qstart=quaternion_from_coeff(ep["start_rotation"])
    w,x,y,z=frame["body_rotation_wxyz"]
    qbody=quaternion_from_coeff([x,y,z,w])
    yaw=float(HeadingSensor._quat_to_xy_heading(None,qbody.inverse()*qstart)[0])
    local=quaternion_rotate_vector(qstart.inverse(),np.array(frame["pre_xyz"],dtype=np.float32)-
                                   np.asarray(ep["start_position"],dtype=np.float32)).astype(np.float32)
    camera_xyz=np.array([-local[2],-local[0],camera["position"][1]])
    cfg_increment=flat["habitat.task.actions.look_down.tilt_angle"]
    if not float(cfg_increment).is_integer() or cfg_increment<=0 or 360%int(cfg_increment):
        raise ValueError("Unsupported internal pitch grid")
    matrices=[(deg,matrix_fn(camera_xyz,yaw,np.deg2rad(deg),0.)) for deg in range(0,360,int(cfg_increment))]
    focal=depth["width"]/(2*np.tan(np.deg2rad(depth["hfov"])/2))
    xyz=np.array([*event["goal_xy"],event["proposed_z_range"][0]])
    inv=inverse_matches(xyz,matrices,focal,eroded)
    fw=forward_matches(xyz,matrices,eroded,metric,focal,cloud_fn,transform_fn)
    old_endpoint=prior["L_expected_endpoint_pre_post_m"]
    verified_pose=np.allclose(camera_xyz,s["view"]["camera_xyz"],rtol=0,atol=2e-6) and abs(float(local[1])-s["view"]["gps_body_height"])<2e-6
    gates=dict(source_rgb_mismatch=sha==rgb_sha==exact_2d[0]["rgb_sha256"],
        sensor_pose_mismatch=bool(verified_pose),runtime_identity_mismatch=mapping["aligned"] and mapping==prior["goal_mapping"],
        endpoint_mismatch=all(a is not None and abs(a-b)<=0.01 for a,b in zip(endpoint,old_endpoint)),
        fallback_depth_unobserved=not would_infer_depth)
    result=mark_pixel(inv,fw,raw,metric,labels[t],eroded,lo,hi,table,{int(o["object_id"]) for o in goals},gates)
    if len(inv)==1:
        u,v=inv[0]["u"],inv[0]["v"]
        if original_filtered[v,u]!=normalized[v,u]:
            result["reasons"].append("target_depth_pixel_changed_by_filter")
            result.update(semantic_id=None,legal_instance=None)
    return dict(uid=uid,cancel_step=event["step"],source_step=t,source_id=sid,recorded_point_xyz=xyz.tolist(),
        rounded_coordinate_precision_m=1e-6,source_rgb_sha256=sha,expected_rgb_sha256=rgb_sha,
        mask_sha256=s["mask"]["binary_sha256"],source_mask_pixels=int(binary.sum()),eroded_pixels=int(eroded.sum()),
        erosion_iterations=erosion,pose_xyz=camera_xyz.tolist(),yaw_rad=yaw,focal_px=focal,pitch_grid_deg=[q for q,_ in matrices],
        inverse_tolerance_px=.01,forward_tolerance_each_axis_m=2e-5,inverse_matches=inv,forward_matches=fw,
        expected_L_endpoint=old_endpoint,replayed_L_endpoint=endpoint,source_file_sha256=HASHES,
        depth_filter_file_sha256=checksum(Path(inspect.getfile(filter_depth))),L_trace_sha256=checksum(trace),
        prior_pixel_report_sha256=checksum(prior_path),script_sha256=checksum(Path(__file__)),**result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","L_arm","previous_sparse_report","output_json"):
        p.add_argument(arg,type=Path)
    p.add_argument("--gpu-device",type=int,default=0)
    a=p.parse_args()
    if a.output_json.exists():
        raise FileExistsError(a.output_json)
    r=probe(a.root.resolve(),a.L_arm.resolve(),a.previous_sparse_report,a.gpu_device)
    with a.output_json.open("x",encoding="utf-8") as f:
        json.dump(r,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({k:r.get(k) for k in ("uid","cancel_step","source_step","pixel","reasons","semantic_id","legal_instance")}))


if __name__=="__main__":
    main()
