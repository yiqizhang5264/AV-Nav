"""Register historical ordinary exploration by scene JPEGs and actual actions before paired camera measurements."""
import argparse
import csv
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import time
from collections import Counter
import source_views as v


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mode_actions(row):
    pattern=re.compile(rb"Step:\s*(\d+)\s*\|\s*Mode:\s*([^|]+?)\s*\|\s*Action:\s*(\d+)")
    sequence=[]
    with Path(row["stdout_path"]).open("rb") as f:
        start,end=int(row["stdout_start_line"]),int(row["stdout_stats_line"])
        for line in itertools.islice(f,start-1,end):
            m=pattern.fullmatch(line.strip())
            if m:
                if int(m[1])!=len(sequence):raise ValueError("Nonconsecutive native steps")
                sequence.append((m[2].decode(),int(m[3])))
    if len(sequence)!=int(row["action_print_count"]):raise ValueError("Wrong number of actions")
    return sequence


def actuate(agent,cmd,tilt):
    if cmd in (1,2,3):return bool(agent.act(cmd))
    if cmd in tilt:
        rot=mn.Quaternion.rotation(mn.Deg(tilt[cmd]),mn.Vector3.x_axis())
        for sensor in agent._sensors.values():sensor.node.rotation=sensor.node.rotation*rot
        return False
    if cmd==0:return False
    raise ValueError("Unknown native action")


def image_binding(camera,images,frames):
    results={}
    orig={t:v.sem.archived_panel(v.cv2,img,camera) for t,img in images.items()}
    sizes={tuple(m["source_panel_size"]) for _,_,_,m in orig.values()}
    if len(sizes)!=1:raise ValueError("Changing montage layout within a trace")
    size=next(iter(sizes))
    rgb={t:v.cv2.resize(v.cv2.resize(f["rgb"],size),v.sem.COMPARE_SIZE,interpolation=v.cv2.INTER_AREA) for t,f in frames.items()}
    for t,(ref,_,valid,meta) in orig.items():
        e=v.sem.errors(ref,rgb[t],valid)
        wrong={u:float(np.mean(v.cv2.mean(v.cv2.absdiff(ref,rgb[u]),mask=valid.astype(np.uint8))[:3])) for u in orig if u!=t}
        near=[u for u,val in wrong.items() if val<e["mae"]+v.sem.GATES["min_wrong_frame_margin"]]
        absolute=(e["mae"]<=v.sem.GATES["max_mae"] and e["p95"]<=v.sem.GATES["max_p95"] and meta["used_fraction_below_title"]>=v.sem.GATES["min_image_fraction"])
        def same_pose(u):
            dist=np.linalg.norm(np.subtract(frames[t]["camera_position"],frames[u]["camera_position"]))
            qa,qb=np.asarray(frames[t]["camera_rotation"]),np.asarray(frames[u]["camera_rotation"])
            cos=min(1.,abs(float(np.dot(qa,qb)/(np.linalg.norm(qa)*np.linalg.norm(qb)))))
            return dist<=.01 and cos>=np.cos(np.deg2rad(.05)/2)
        verdict="unbound"
        if absolute and wrong:
            if not near:verdict="unique_sampled_pose"
            elif all(same_pose(u) for u in near):verdict="equivalent_sampled_poses"
        results[t]=dict(t=t,jpeg=meta["source"],sha256=meta["sha256"],valid_area=meta["used_fraction_below_title"],
                        own_mae=e["mae"],own_p95=e["p95"],competing_steps=near,nearest_other=min(wrong.values()) if wrong else None,
                        binding=verdict)
    return results


def measured_detections(service,image,labels,category,legal,table):
    encoded,boxes=service.target_boxes(image,category)
    records=[];topmask=None
    for b in boxes:
        m=service.mask(encoded,b,labels.shape)
        if topmask is None:topmask=m
        hist=Counter(map(int,labels[m].tolist()));nm=int(m.sum())
        gt=v.offline_metrics(labels,m,legal)
        for item in gt:
            inter=hist[item["instance"]];item["intersection"]=inter
            item["purity"]=inter/nm if nm else 0
        records.append(dict(**b,mask_pixels=nm,legal=gt,source_instances=[dict(id=i,count=n,raw=table.get(i,{}).get("category")) for i,n in hist.most_common()]))
    return records,topmask


def source_class(dets,legal,cat,table,complete):
    top=dets[0];best=max(top["legal"],key=lambda g:g["mask_iou"],default=None)
    exact=sum(g["pixels"] for g in top["legal"])
    target_names={v.sem.name_key(table[n]["category"]) for n in legal}|{v.sem.name_key(cat),v.sem.name_key(v.ALIASES[cat])}
    nonlegal=sum(g["count"] for g in top["source_instances"] if g["id"] not in legal and v.sem.name_key(g["raw"]) in target_names)
    fraction=nonlegal/top["mask_pixels"] if top["mask_pixels"] else 0
    if best is not None and best["mask_iou"]>=.5:return ("sufficient_strong" if top["confidence"]>=.8 else "weak_true"),best["instance"],fraction
    if not complete:return "incomplete_goal_map_unbound",None,fraction
    if fraction>.5:return "nonlegal_same_raw_category",None,fraction
    if not exact:return "no_legal_pixels",None,fraction
    if any(g["purity"]>.5 for g in top["legal"]):return "partial_legal_mask",None,fraction
    return "visible_but_unbound",None,fraction


def desired_controls(depth,mask):
    y,x=np.where(mask&np.isfinite(depth)&(depth>=.5)&(depth<=5))
    if not len(x):return {}
    f=320/np.tan(np.deg2rad(79/2));z=depth[y,x]
    ax,az=np.median((x-320)*z/f),np.median(z)
    steer=int(np.rint(np.rad2deg(np.arctan2(ax,az))/30))
    plans={"direct":[2 if steer<0 else 3]*abs(steer)+[1]}
    for name,turn in [("offset_left",2),("offset_right",3)]:
        approach=[turn,turn,1];yaw,dx,dz=v.plan_pose(approach)
        bearing=np.rad2deg(np.arctan2(ax-dx,az-dz))
        diff=((bearing-np.rad2deg(yaw)+180)%360)-180
        repeats=int(np.rint(diff/30))
        plans[name]=approach+[2 if repeats<0 else 3]*abs(repeats)
    return plans


def trial(row,out,gpu,service,independent):
    seq=mode_actions(row);uid=row["episode_uid"]; n=len(seq)
    lo=next((t for t,(mode,_) in enumerate(seq) if mode=="explore"),None)
    if lo is None:return dict(uid=uid,status="no_ordinary_explore",actions=n)
    end=next((t for t in range(lo,n) if seq[t][0]!="explore"),n)
    hi=min(end,lo+24)-1
    wanted=sorted(set(range(max(0,lo-1),min(n,hi+7)))|{0})
    settings=geo.settings(Path(row["provenance_path"]).with_name("stderr.log"))
    flat,_=geo.extract_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,groups,_=geo.episode_geometry(row,settings)
    dataset=geo.load_dataset(Path(row["dataset_file"]))[0]
    cat=row["target_category"];goals=dataset["goals_by_category"][key]
    table=v.sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt")))
    c,cam,tilt=v.sem.camera_and_actions(v.hs,flat)
    cfg,_=motion.create_config(v.hs,row,ep,mesh,settings,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=gpu
    d=v.hs.CameraSensorSpec();d.uuid="depth";d.sensor_type=v.hs.SensorType.DEPTH
    d.sensor_subtype=c[0].sensor_subtype;d.resolution=c[0].resolution;d.position=c[0].position;d.orientation=c[0].orientation;d.hfov=c[0].hfov
    cfg.agents[0].sensor_specifications=[*c,d]
    engine=v.hs.Simulator(v.hs.Configuration(cfg.sim_cfg,cfg.agents))
    try:
        agent=engine.get_agent(0);v.set_start(agent,ep)
        target=v.sem.goal_mapping(engine.semantic_scene,table,[g for g in goals if g.get("view_points")],cat)
        legal=[x["semantic_id"] for x in target["goals"] if not x["reasons"]]
        full_map=target["aligned"]
        distance=geo.distance_query(v.hs,engine.pathfinder,np.concatenate([obj[2] for obj in groups]))
        gold=[json.loads(l) for l in Path(independent["poses_jsonl"]).read_bytes().splitlines()]
        if sha(Path(independent["poses_jsonl"]))!=independent["poses_sha256"] or len(gold)!=n or independent["action_bytes_sha256"]!=v.sha(bytes(cmd for _,cmd in seq)):raise ValueError("Different independent pose/action source")
        poses=[];frames={};pitch=0;max_translation=0.;max_rotation_deg=0.;max_tilt_delta=0.
        for t,(_,cmd) in enumerate(seq):
            st=agent.get_state();poses.append(st.position.copy())
            rr=gold[t];qa=v.np.asarray(v.sem.q_wxyz(st.rotation));qb=v.np.roll(v.np.asarray(rr["rotation_xyzw"]),1)
            cosine=min(1.,abs(float(np.dot(qa,qb)/(np.linalg.norm(qa)*np.linalg.norm(qb)))))
            max_rotation_deg=max(max_rotation_deg,float(np.rad2deg(2*np.arccos(cosine))))
            max_translation=max(max_translation,float(np.linalg.norm(st.position-np.asarray(rr["xyz"]))))
            max_tilt_delta=max(max_tilt_delta,abs(pitch-rr["camera_tilt_degrees_from_source_actions"]))
            if t in wanted:
                raw=engine.get_sensor_observations()
                fr=st.sensor_states["rgb"]
                frames[t]=dict(rgb=v.rgb_only(raw).copy(),depth=raw["depth"].copy(),sem=raw["semantic"].copy(),camera_position=fr.position.tolist(),camera_rotation=v.sem.q_wxyz(fr.rotation),
                               pitch=pitch)
            actuate(agent,cmd,tilt)
            pitch+=tilt.get(cmd,0)
        poses.append(agent.get_state().position.copy())
        # These terminal geometry fields are used only to test trajectory registration.
        metrics=json.loads(row["metrics_json"]);observed=[distance(poses[-2]),distance(poses[-1])]
        expected=[float(metrics["distance_to_goal"])+float(metrics["distance_to_goal_reward"]),float(metrics["distance_to_goal"])]
        height=float(np.ptp(np.asarray(poses)[:,1]))
        geo_ok=(max_translation<=.01 and max_rotation_deg<=.05 and max_tilt_delta<.001) and all(x is not None and abs(x-y)<=.01 for x,y in zip(observed,expected)) and bool(metrics["traveled_stairs"])==(height>.9)
        summary=dict(uid=uid,dataset_row_sha=row["dataset_row_sha256"],category=cat,prefix_start=lo,prefix_end_inclusive=hi,
                     first_segment_total=end-lo,examined_actions=hi-lo+1,action_sha=v.sha(bytes(a for _,a in seq)),
                     source_goals=dict(all_exact=full_map,usable_ids=legal,unresolved=[x for x in target["goals"] if x["reasons"]]),
                     native_pose_crosscheck=dict(xyz_max_error_m=max_translation,rotation_max_error_deg=max_rotation_deg,tilt_max_error_deg=max_tilt_delta),
                     terminal_geometry=dict(expected_pre_post=expected,replayed=observed,height_span=height,passed=geo_ok))
        photos={t:Path(row["image_dir"])/(str(t)+".jpg") for t in wanted}
        if any(not path.is_file() for path in photos.values()):
            return dict(**summary,status="missing_archived_camera",missing=[t for t,p in photos.items() if not p.is_file()])
        ref=image_binding(cam,photos,frames);summary["jpeg_binding"]=list(ref.values())
        if not geo_ok:return dict(**summary,status="global_geometry_unbound")
        cue=None; tested=[]
        for t in range(lo,hi+1):
            if ref[t]["binding"]=="unbound":return dict(**summary,status="unbound_step_before_first_cue",censored_at=t,tested=tested)
            enc,bs=service.target_boxes(frames[t]["rgb"],cat)
            tested.append(dict(t=t,n_target_boxes=len(bs)))
            if bs:cue=t;break
        summary["tested"]=tested
        if cue is None:return dict(**summary,status="no_cue_in_bound_prefix")
        fr=frames[cue];dets,mask=measured_detections(service,fr["rgb"],fr["sem"],cat,legal,table)
        role,sid,nonlegal=source_class(dets,legal,cat,table,full_map)
        v.snapshot(out,"source",fr["rgb"],fr["depth"],mask)
        summary.update(cue_t=cue,cue_action=seq[cue][1],source_role=role,source_instance=sid,source_detections=dets,source_same_category_nonlegal_fraction=nonlegal,
                       source_pose=dict(position=fr["camera_position"],rotation=fr["camera_rotation"],pitch=fr["pitch"]),ordinary=[],branches={})
        for t in range(cue+1,min(n,cue+7)):
            if ref[t]["binding"]=="unbound":
                summary["ordinary"].append(dict(t=t,bound=False));continue
            df,_=measured_detections(service,frames[t]["rgb"],frames[t]["sem"],cat,legal,table)
            summary["ordinary"].append(dict(t=t,bound=True,mode=seq[t][0],source_next_actions=[j for _,j in seq[cue:t]],detections=df))
        plans=desired_controls(fr["depth"],mask) if fr["pitch"]==0 else {}
        if not plans:return dict(**summary,status="cue_unmodeled_camera_pitch_or_depth")
        v.dump(out/"pre_forks.json",dict(uid=uid,t=cue,source_rgb_sha=v.sha(fr["rgb"].tobytes()),source_mask_sha=v.sha(mask.tobytes()),plans=plans))
        for tag,commands in plans.items():
            v.set_start(agent,ep)
            for _,act in seq[:cue]:actuate(agent,act,tilt)
            start=engine.get_sensor_observations()
            if v.sha(v.rgb_only(start).tobytes())!=v.sha(fr["rgb"].tobytes()):raise ValueError("Fork source RGB mismatch")
            path=[]
            for j,act in enumerate(commands,1):
                old=agent.get_state().position.copy(); collision=actuate(agent,act,tilt); st=agent.get_state()
                moved=float(np.linalg.norm(st.position-old));raw=engine.get_sensor_observations();sight=v.rgb_only(raw)
                box,_=measured_detections(service,sight,raw["semantic"],cat,legal,table)
                path.append(dict(cost=j,action=act,moved_m=moved,collision=collision,achieved=act!=1 or abs(moved-.25)<.02,body=st.position.tolist(),
                                 camera_position=st.sensor_states["rgb"].position.tolist(),camera_rotation=v.sem.q_wxyz(st.sensor_states["rgb"].rotation),
                                 rgb_sha=v.sha(sight.tobytes()),detections=box))
            summary["branches"][tag]=dict(commands=commands,trace=path,achieved=all(z["achieved"] for z in path))
        return dict(**summary,status="bound_cue_with_forks")
    finally:
        engine.close()


def run(a):
    seal=read(a.registration)
    if sha(a.registration)!=a.registration_sha or sha(a.master)!=seal["master_sha256"]:raise ValueError("Master/selection SHA mismatch")
    rows={r["episode_uid"]:r for r in csv.DictReader(a.master.open(encoding="utf-8-sig"))}
    ident=read(a.independent)
    if sha(a.independent)!=a.independent_sha or ident["registration_sha256"]!=a.registration_sha:raise ValueError("Independent sensorless trajectory reference mismatch")
    reference={r["uid"]:r for r in ident["entries"]}
    selected=seal["chosen"][a.offset:a.offset+a.count]
    for i in selected:
        r=rows[i["uid"]]
        if r["scene_id"]!=i["scene"] or r["dataset_row_sha256"]!=i["source_identity_sha256"]:raise ValueError("UID mismatch")
    a.out.mkdir(parents=True,exist_ok=False);service=v.Services(a)
    v.dump(a.out/"protocol.json",dict(registration_sha=a.registration_sha,independent_pose_sha=a.independent_sha,uids=[r["uid"] for r in selected],rule="First contiguous ordinary explore segment, max 24 logged actions. Stop source search at first missing/unbound observation. Qwen never called. Source proposals use deployed YOLO; original JPEG colors are approximately bound, not encoded tensor checksums. Each old-route step bound independently. Horizontal direct or +/-60 degrees followed by one 25cm translation, then yaw back to the measured source. Include diagnostic nonlegal/mixed labels; conditional detection only.",photo_gates=v.sem.GATES))
    with (a.out/"rows.jsonl").open("x",buffering=1) as f:
        for r in selected:
            out=a.out/r["uid"].replace(":","_");out.mkdir()
            try:
                while True:
                    if a.renderer_lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:time.sleep(5);continue
                    with a.renderer_lock.open("a") as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        if a.renderer_lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:continue
                        item=trial(rows[r["uid"]],out,a.gpu,service,reference[r["uid"]])
                    break
            except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
                item=dict(uid=r["uid"],status="error",detail=str(error))
            v.dump(out/"result.json",item);f.write(json.dumps(item,allow_nan=False)+"\n")
    v.dump(a.out/"complete.json",dict(n=len(selected)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("registration","master","out","renderer-lock","independent"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--independent-sha",required=True)
    p.add_argument("--registration-sha",required=True);p.add_argument("--offset",type=int,default=0);p.add_argument("--count",type=int,default=3)
    p.add_argument("--gpu",type=int,default=2);p.add_argument("--yolo-port",type=int,default=17661);p.add_argument("--sam-port",type=int,default=17662)
    a=p.parse_args()
    rt=read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,rt["paths"])]
    import cv2,habitat_sim as hs,numpy as np,magnum as mn,requests
    import probe_semantic_windows as sem,probe_habitat_motion as motion,probe_action_geometry as geo
    from vlfm.vlm import server_wrapper as wire
    v.cv2,v.np,v.hs,v.sem,v.requests,v.wire=cv2,np,hs,sem,requests,wire
    cv2.setNumThreads(1);run(a)
