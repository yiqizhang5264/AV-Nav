"""Compare a withdrawn L candidate's saved masks with new, byte-aligned RGB/semantic source frames."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import zlib

import numpy as np

import audit_aa_candidate_sources as lineage
import compare_aa_sentinels as compare
import probe_action_geometry as geometry
import probe_habitat_motion as motion
import probe_semantic_windows as sem
from build_episode_index import checksum


def choose_sources(withdrawals, sources, limit):
    if limit not in range(1,5):
        raise ValueError("Select between one and four source frames per episode")
    picks,omitted={},[]
    # Diagnostic order uses the first withdrawal mentioning a source, then source ID.
    for c in sorted(withdrawals,key=lambda c:c["step"]):
        for i in sorted(c["source_ids"]):
            if i in picks:
                picks[i]["withdrawal_steps"].append(c["step"])
            else:
                picks[i]=dict(source=sources[i],withdrawal_steps=[c["step"]])
    groups=defaultdict(list)
    for i,pick in picks.items():
        s=pick["source"]
        if not s["snapshot_verified"] or not s["view"].get("rgb_sha256"):
            why="missing_verified_mask_or_source_rgb"
        elif s["view"]["camera"]!=0:
            why="unsupported_camera"
        elif s["step"] not in groups and len(groups)>=limit:
            why="frame_budget"
        else:
            groups[s["step"]].append(pick)
            continue
        omitted.append(dict(source_id=i,step=s["step"],withdrawal_steps=pick["withdrawal_steps"],reason=why))
    return dict(groups),omitted


def checked_mask(root, source):
    meta=source["mask"]
    if not lineage.verify_mask(root,meta,source["mask_pixels"]):
        raise ValueError("Source mask unavailable")
    packed=zlib.decompress((root/meta["file"]).read_bytes())
    h,w=meta["shape"]
    return np.unpackbits(np.frombuffer(packed,np.uint8),bitorder="big")[:h*w].reshape(h,w).astype(bool)


def policy_pose(episode,world_xyz):
    x,y,z,w=episode["start_rotation"]
    if abs(x)+abs(z)>1e-5 or not math.isclose(w*w+y*y,1.0,abs_tol=1e-5):
        raise ValueError("Unsupported initial body rotation")
    dx,dy,dz=np.asarray(world_xyz)-np.asarray(episode["start_position"])
    yaw=2*math.atan2(y,w)
    local_x=math.cos(yaw)*dx-math.sin(yaw)*dz
    local_z=math.sin(yaw)*dx+math.cos(yaw)*dz
    return np.array([-local_z,-local_x,dy])


def measure(mask, labels, rgb, expected_sha, goal_ids, table_ids, gates):
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError("Expected a raw H×W×3 uint8 RGB array")
    digest=hashlib.sha256(np.ascontiguousarray(rgb).view(np.uint8)).hexdigest()
    reasons=[name for name,passed in gates.items() if not passed]
    if digest!=expected_sha:
        reasons.append("source_rgb_sha_mismatch")
    if labels.shape!=rgb.shape[:2] or mask.shape!=rgb.shape[:2] or not np.issubdtype(labels.dtype,np.integer):
        reasons.append("source_pixel_layout_mismatch")
    out=dict(rgb_sha256=digest,expected_rgb_sha256=expected_sha,reasons=reasons,overlap=None)
    if reasons:
        return out
    h=sem.label_histogram(labels,rgb.shape[:2])
    table_set={i for i in table_ids if i>0}
    if not any(k in table_set and n for k,n in h.items()):
        reasons.append("no_known_instance_pixels_in_frame")
        return out
    if not np.any(mask):
        reasons.append("empty_source_mask")
        return out
    m_values,m_counts=np.unique(labels[mask],return_counts=True)
    counts={int(k):int(v) for k,v in zip(m_values,m_counts)}
    n=int(np.count_nonzero(mask))
    per_id=[]
    for i in sorted(goal_ids):
        both,visible=counts.get(i,0),h.get(i,0)
        per_id.append(dict(id=i,mask_intersection=both,visible_instance_pixels=visible,
            fraction_of_mask=both/n,visible_coverage=both/visible if visible else None,
            iou=both/(n+visible-both)))
    legal=sum(v["mask_intersection"] for v in per_id)
    known=sum(v for k,v in counts.items() if k in table_set)
    out["overlap"]=dict(mask_pixels=n,legal_instance_pixels=legal,other_known_pixels=known-legal,
        unmapped_or_background_pixels=n-known,legal_fraction_of_mask=legal/n,by_instance=per_id)
    return out


def render(hs, master, arm, selected, decisions, metrics, groups, gpu):
    # Use the actual completed L arm's resolved Habitat settings and data links.
    row=dict(master,source_root=str(arm/"workspace"))
    stderr=arm/"stderr.log"
    run=geometry.settings(stderr)
    flat,block=geometry.extract_config(stderr)
    ep,mesh,key,goal_views,dataset_sha=geometry.episode_geometry(row,run)
    objects=geometry.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][key]
    valid_goals=[objects[i] for i,_,_ in goal_views]
    if (selected["dataset_sha256"]!=dataset_sha or selected["goals_key"]!=key or
        len(valid_goals)!=selected["goal_instances"] or
        sum(len(o["view_points"]) for o in valid_goals)!=selected["legal_viewpoints"]):
        raise ValueError("Different active L goal identity/viewpoint set")
    specs,camera,tilt=sem.camera_and_actions(hs,flat)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=True
    cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=gpu
    cfg.agents[0].sensor_specifications=specs
    cfg=hs.Configuration(cfg.sim_cfg,cfg.agents)
    table_path=mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt"))
    table=sem.semantic_table(table_path)
    engine=hs.Simulator(cfg)
    actions=[r["action"] for r in decisions]
    labels={}
    try:
        if not engine.pathfinder.is_loaded:
            raise ValueError("No active navigation mesh")
        mapping=sem.goal_mapping(engine.semantic_scene,table,valid_goals,row["target_category"])
        rgb,_,frames,poses,distance=sem.observe(hs,engine,ep,actions,sorted(groups),
            np.concatenate([views for _,_,views in goal_views]),tilt,retain_labels=labels)
        # Endpoint is measured for this replica, whose future may differ from the old baseline.
        prior,last=distance(poses[-2]),distance(poses[-1])
        expected_post=metrics["distance_to_goal"]
        expected_pre=expected_post+metrics["distance_to_goal_reward"]
        endpoint_ok=all(a is not None and abs(a-b)<=0.01 for a,b in ((prior,expected_pre),(last,expected_post)))
        stair_ok=metrics.get("traveled_stairs") in (0,1) and bool(metrics["traveled_stairs"])==(np.ptp(poses[:,1])>.9)
    finally:
        engine.close()
    results=[]
    for t,picks in sorted(groups.items()):
        for p in picks:
            source=p["source"]
            v=source["view"]
            pose=policy_pose(ep,frames[t]["pre_xyz"])
            observed=[*v["camera_xyz"][:2],v["gps_body_height"]]
            pose_ok=np.allclose(observed,pose,rtol=0,atol=1e-4)
            mask=checked_mask(arm/"observer.jsonl.masks",source)
            gates=dict(goal_mapping_disagreement=mapping["aligned"],
                endpoint_disagreement=endpoint_ok,stairs_disagreement=stair_ok,body_pose_disagreement=pose_ok)
            rec=measure(mask,labels[t],rgb[t],v["rgb_sha256"],{int(o["object_id"]) for o in valid_goals},table,gates)
            results.append(dict(step=t,source_id=source["source_id"],withdrawal_steps=p["withdrawal_steps"],
                source_bbox_px=source["bbox_px"],recorded_pose=observed,replayed_pose=pose.tolist(),
                mask_sha256=source["mask"]["binary_sha256"],**rec))
    return dict(results=results,goal_mapping=mapping,selected_steps=sorted(groups),camera=camera,
        L_expected_endpoint_pre_post_m=[expected_pre,expected_post],replayed_endpoint_pre_post_m=[prior,last],
        replayed_height_range_m=float(np.ptp(poses[:,1])),mesh=str(mesh),table_sha256=checksum(table_path),
        L_config_block_sha256=block["extracted_block_sha256"],habitat_sim=str(hs.__file__),
        RGB_semantic_same_pose_checked=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","L_arm","output_json"):
        p.add_argument(k,type=Path)
    p.add_argument("--max-frames",type=int,choices=range(1,5),default=4)
    p.add_argument("--gpu-device",type=int,default=0)
    a=p.parse_args()
    if a.output_json.exists():
        raise FileExistsError(a.output_json)
    root,arm=a.root.resolve(),a.L_arm.resolve()
    launch=json.loads((arm/"launch.json").read_text(encoding="utf-8"))
    validated=json.loads((arm/"validated.json").read_text(encoding="utf-8"))
    if launch["arm"]!="L" or validated["uid"]!=launch["uid"] or validated["stdout_sha256"]!=checksum(arm/"stdout.log"):
        raise ValueError("Completed L-arm identity or stdout digest mismatch")
    uid=launch["uid"]
    from run_aa_sentinel import indexed
    master=indexed(root,uid)
    complete=[r for r in lineage.jsonl(root/"diagnostics/full_opportunities_01/episodes.jsonl") if r["episode_uid"]==uid]
    if len(complete)!=1:
        raise ValueError("Historical identity unavailable")
    arm_record=compare.replay(arm,master,complete[0])
    if not arm_record["complete"]:
        raise ValueError(arm_record["errors"])
    trace=arm/"observer.jsonl"
    summary,sources,_=lineage.analyse(trace,arm/"stdout.log",root/"diagnostics/module_events_02/timeline.jsonl.gz",[])
    groups,omitted=choose_sources(summary["L_withdrawals"],sources,a.max_frames)
    report=dict(uid=uid,arm_directory=str(arm),withdrawal_count=len(summary["L_withdrawals"]),
        omitted=omitted,rendered=False,source_trace_sha256=checksum(trace),
        actual_L_action_sha256=hashlib.sha256(bytes(r["action"] for r in arm_record["rows"])).hexdigest(),
        script_sha256=checksum(Path(__file__)),scope="Pixel overlap measures a 2-D source mask; depth projection and later retained-point identity require separate evidence.")
    if groups:
        import habitat_sim as hs
        report.update(render(hs,master,arm,json.loads((arm/"selected.json").read_text(encoding="utf-8")),
            arm_record["rows"],arm_record["metrics"],groups,a.gpu_device))
        report["rendered"]=True
    with a.output_json.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(uid=uid,withdrawals=report["withdrawal_count"],rendered=report["rendered"],
        released_masks=sum(r["overlap"] is not None for r in report.get("results",[])))))


if __name__=="__main__":
    main()
