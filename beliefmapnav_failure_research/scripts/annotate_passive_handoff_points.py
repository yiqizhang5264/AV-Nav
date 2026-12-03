"""Label fresh passive gate points and check historical correspondence for the matched HM3D handoff pair."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from audit_aa_candidate_sources import stdout_steps, verify_mask
from audit_goal_surface_texture import calibrated_bxs_surface, ray_for_selected
from audit_matched_handoff_appearance import gl_renderer
from build_episode_index import checksum
from probe_aa_source_instances import policy_pose
import probe_action_geometry as geo
import probe_habitat_motion as motion
import probe_semantic_windows as sem
from replay_full_opportunities import grouped_steps


def read(p):
    return json.loads(p.read_text())


def lines(p):
    with p.open() as stream:
        return list(map(json.loads,stream))


def pick_views(imgroot,steps,camera):
    directories=[p for p in imgroot.glob("*") if p.is_dir()]
    if len(directories)!=1 or any(not (directories[0]/f"{t}.jpg").is_file() for t in steps):
        return None
    return {t:sem.archived_panel(cv2,directories[0]/f"{t}.jpg",camera) for t in steps}


def check(value,text):
    if not value:
        raise ValueError(text)


def label(root,directory):
    import habitat_sim as hs
    sel=read(directory/"selected.json")
    end=read(directory/"diagnostic_end.json")
    hdr,*obs=lines(directory/"observer.jsonl")
    header,*entries=lines(directory/"gate.jsonl")
    footer=entries.pop()
    uid=sel["uid"];n=len(obs)
    check(uid in ("bxsVRursffK:81","bxsVRursffK:52") and end["uid"]==hdr["uid"]==header["uid"]==uid
          and sel["category"]=="toilet" and Path(sel["scene_id"]).name=="bxsVRursffK.basis.glb","Mismatched capture identities")
    check(Path(hs.__file__).resolve()==Path(sel["package_origins"]["habitat_sim"]).resolve(),"Wrong native runtime")
    check(footer["kind"]=="close" and footer["steps"]==n and n and
          [r["t"] for r in obs]==list(range(n)) and end["status"] in ("prefix_cap","natural_terminal"),"Incomplete decision records")
    cap=end["status"]=="prefix_cap"
    check(end["prior_actions"]==n and end["spatial_hits"]==footer["spatial_hits"] and
          end["release_count"]==footer["release_count"] and footer["completed"]== (not cap),
          "Closure metadata disagrees with the diagnostic end marker")
    check(footer["release_count"]==0 and not any(x.get("release") for x in entries),"Expected a passive capture")
    steps=stdout_steps(directory/"worker.log")
    sequence=[(r["mode"],r["action"]) for r in obs]
    check([(m,a) for m,a,_ in steps]==sequence,"Action/mode disagreement between observer and worker")
    targets=[x for x in entries if x["kind"] in ("insert","spatial_gate")]
    hits=[x for x in targets if x["kind"]=="spatial_gate"]
    first=next((x["t"] for x in hits if x["qualifies"]),None)
    check(len(hits)==footer["spatial_hits"] and first==footer["first_eligible_step"]==end.get("gate"),"Gate eligibility mismatch")
    appearance=root/"diagnostics/matched_handoff_cpu_01/matched_handoff_01.json"
    previous=next(v for v in read(appearance)["cases"] if v["uid"]==uid)
    row=next(r for r in geo.read_csv(root/"data/episode_master_index.csv") if r["episode_uid"]==uid)
    native=next(r for r in map(json.loads,(root/"diagnostics/full_opportunities_01/episodes.jsonl").open()) if r["episode_uid"]==uid)
    _,original,err=next(grouped_steps([row]))
    check(not err and original and native["status"]=="aligned" and n<=len(original),"Incomplete original trajectory")
    ref=[(m,a) for m,a,_ in original]
    check(hashlib.sha256(bytes(a for _,a in ref)).hexdigest()==native["actions_sha256"]==previous["actions_sha256"],
          "Original action checksums differ")
    first_action=next((i for i in range(n) if sequence[i][1]!=ref[i][1]),None)
    first_mode=next((i for i in range(n) if sequence[i][0]!=ref[i][0]),None)
    original_log=Path(row["provenance_path"]).with_name("stderr.log")
    run=geo.settings(original_log);flat,config=geo.extract_config(original_log)
    ep,mesh,key,groups,dataset_sha=geo.episode_geometry(row,run)
    check(dataset_sha==sel["dataset_sha256"]==previous["dataset_sha256"] and
          config["extracted_block_sha256"]==sel["config_block_sha256"]==previous["config_sha256"] and
          row["dataset_row_sha256"]==sel["episode_sha256"] and ep["start_position"]==sel["start_position"]
          and ep["start_rotation"]==sel["start_rotation"] and key==sel["goals_key"],"Configuration or episode changed")
    check(hdr["source_sha256"]["vlfm.policy.base_objectnav_policy"]==header["policy_sha256"]==row["policy_sha256"]==previous["policy_sha256"],"Active policy mismatch")
    radius=float(flat["habitat.task.measurements.success.success_distance"])
    ids=sorted(int(g[1]) for g in groups)
    check(ids==sorted(g["semantic_id"] for g in previous["legal_objects"]),"Legal instances differ")
    cameras,cam,tilt=sem.camera_and_actions(hs,flat)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=-1
    cfg.agents[0].sensor_specifications=cameras
    actions=[r["action"] for r in obs]
    history_steps=[f["t"] for f in previous["sample"] if f["t"]<n]
    render_steps=sorted(set(history_steps)|{x["t"] for x in targets})
    sim=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    try:
        renderer=gl_renderer()
        rgbs,hist,frames,poses,_=sem.observe(hs,sim,ep,actions,render_steps,np.concatenate([g[2] for g in groups]),tilt)
    finally:
        sim.close()
    pose_error=max(np.linalg.norm(policy_pose(ep,p)[:2]-r["xy"]) for p,r in zip(poses,obs))
    check(pose_error<1e-4,"Fresh action replay disagrees with observed XY")
    original_images={t:sem.archived_panel(cv2,Path(row["image_dir"])/f"{t}.jpg",cam) for t in history_steps}
    historical_reg=sem.compare_window(cv2,history_steps,original_images,rgbs) if len(history_steps)>=2 else {}
    fresh_images=pick_views(directory/"merge_images",history_steps,cam)
    fresh_reg=sem.compare_window(cv2,history_steps,fresh_images,rgbs) if fresh_images and len(history_steps)>=2 else {}
    windows=[]
    for f in previous["sample"]:
        t=f["t"]
        if t>=n:
            windows.append(dict(t=t,status="outside_completed_prefix"));continue
        ref_frame=historical_reg.get(t,{})
        x=fresh_reg.get(t,{})
        raw=obs[t]["views"][0].get("rgb_sha256")
        cpu_sha=hashlib.sha256(np.ascontiguousarray(rgbs[t]).tobytes()).hexdigest()
        prefix_ok=first_action is None or first_action>=t
        geo_err=abs(frames[t]["pre_distance_m"]-f["pre_geodesic_m"])
        if not prefix_ok:
            status="original_actions_diverged_before_view"
        elif f["semantic"] is None:
            status="original_view_not_registered"
        elif geo_err>=1e-4 or not ref_frame.get("aligned"):
            status="original_view_registration_failed"
        elif not x.get("aligned") and raw!=cpu_sha:
            status="fresh_raw_or_jpeg_registration_missing"
        else:
            status="registered_fresh_and_historical_view"
        windows.append(dict(t=t,status=status,recorded_fresh_rgb_sha256=raw,mesa_rgb_sha256=cpu_sha,
            raw_fresh_equals_mesa=None if raw is None else raw==cpu_sha,
            fresh_jpg_vs_mesa=x,historical_jpg_vs_fresh_mesa=ref_frame,native_pre_distance_difference_m=geo_err,
            legal_pixels_cpu={k:hist[t].get(k,0) for k in ids}))
    surf,cal=calibrated_bxs_surface(root)
    check(all(x["agrees"] for x in cal) and surf.palette_sha256==previous["semantic_palette_sha256"],"Original surface calibrations failed")
    events=[]
    for entry in targets:
        t=entry["t"]
        lookup,=[e for e in obs[t]["events"] if e["kind"]=="lookup"]
        check(lookup["goal"] is not None and np.allclose(entry["goal"],lookup["goal"],atol=5e-6,rtol=0),
              "Gate point differs from selected lookup")
        ray=ray_for_selected(surf,sel,obs,t)
        if "source_id" in ray:
            own,=[e for e in obs[ray["source_step"]]["events"] if e["kind"]=="mask" and e["source"]==ray["source_id"]]
            stored=verify_mask(directory/"observer.jsonl.masks",own["mask"],own["pixels"])
            ray["mask_contents_available"]=stored
        ident=ray["assigned_id"]
        event=dict(t=t,kind=entry["kind"],qualifies=entry.get("qualifies"),first_eligible=entry.get("first_eligible"),
                   eligibility=entry.get("eligibility"),reason=entry.get("reason"),
                   label="unknown" if ident is None or ident==0 else ("task_instance" if ident in ids else "other_mapped_instance"),
                   selected_id=ident,source=ray,goals_key=key,pre_native_geodesic_m=frames[t]["pre_distance_m"],
                   hypothetical_stop_legal=frames[t]["pre_distance_m"]<radius,
                   reported_mode=obs[t]["mode"],issued_action=obs[t]["action"],goal_xy=lookup["goal"],
                   habitat_actions_unchanged_before_view=first_action is None or first_action>=t)
        events.append(event)
    return dict(uid=uid,record_directory=str(directory),scope="fresh passive control prefix",diagnostic_end=end,
        steps=n,capped=cap,gate_footer=footer,first_eligible=first,first_different_action=first_action,first_different_mode=first_mode,
        original_action_count=len(ref),original_outcome=int(row["success"]),pre_pose_max_error_m=float(pose_error),
        events=events,windows=windows,calibrations=[dict(uid=c["uid"],t=c["t"],agrees=c["agrees"]) for c in cal],
        llvmpipe=renderer,scene_mesh_sha256=surf.sha256,semantic_palette_sha256=surf.palette_sha256,
        fresh_file_sha256={name:checksum(directory/name) for name in ["selected.json","worker.log","observer.jsonl","gate.jsonl","diagnostic_end.json"]},
        history_action_sha256=previous["actions_sha256"],fresh_action_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
        aligned_historical_report_sha256=checksum(appearance),script_sha256=checksum(Path(__file__)),
        interpretation="Surface identity and eligibility apply to this fresh passive trajectory. Equal issued actions, poses and registered views "
                       "cannot authenticate historical selected-point lineage. Zero qualifying hits in a capped prefix is only a prefix finding.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("arm",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    data=label(a.root.resolve(),a.arm.resolve())
    with a.out.open("x",encoding="utf-8") as out:
        json.dump(data,out,ensure_ascii=False,indent=2,allow_nan=False);out.write("\n")
    print(data["uid"],data["steps"],data["first_eligible"],[(v["t"],v["selected_id"]) for v in data["events"]])

