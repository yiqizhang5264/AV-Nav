"""Probe recorded HM3D actions and certify selected rendered views against the original RGB archive."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np


def load_lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return {r["episode_uid"]: r for r in map(json.loads, f)}


def observe(hs, engine, ep, actions, times, views, tilt, *, retain_labels=None, retain_depth=None):
    """Historical actions incl. camera pitch. Compare quaternion directions after unit normalization."""
    import magnum as mn
    import probe_action_geometry as geo
    import probe_semantic_windows as sem
    distance=geo.distance_query(hs,engine.pathfinder,views)
    agent=engine.get_agent(0)
    initial=agent.get_state()
    initial.position,initial.rotation,initial.sensor_states=ep["start_position"],ep["start_rotation"],{}
    agent.set_state(initial,True)
    poses,images,hist,frames=[],{},{},{}
    for t,a in enumerate(actions):
        state=agent.get_state()
        poses.append(state.position.copy())
        if t in times:
            obs=engine.get_sensor_observations()
            cam=state.sensor_states["rgb"]
            q=np.asarray(sem.q_wxyz(cam.rotation))
            for uuid in ("semantic","depth"):
                paired=state.sensor_states[uuid]
                s=np.asarray(sem.q_wxyz(paired.rotation))
                if (not np.allclose(cam.position,paired.position,atol=1e-6,rtol=0) or
                        min(np.linalg.norm(q/np.linalg.norm(q)-s/np.linalg.norm(s)),
                            np.linalg.norm(q/np.linalg.norm(q)+s/np.linalg.norm(s)))>1e-6):
                    raise ValueError(f"Distinct RGB/{uuid} poses at {t}: {cam.position}, {paired.position}, {q}, {s}")
            image=np.ascontiguousarray(obs["rgb"][:,:,:3])
            images[t]=image
            hist[t]=sem.label_histogram(obs["semantic"],image.shape[:2])
            if retain_labels is not None:
                retain_labels[t]=obs["semantic"].copy()
            if retain_depth is not None:
                retain_depth[t]=obs["depth"].copy()
            frames[t]=dict(pre_xyz=state.position.tolist(),pre_distance_m=distance(state.position),
                           sensor_position=cam.position.tolist(),sensor_rotation_wxyz=q.tolist())
        if a in (1,2,3):
            agent.act(a)
        elif a in tilt:
            rotation=mn.Quaternion.rotation(mn.Deg(tilt[a]),mn.Vector3.x_axis())
            for sensor in agent._sensors.values():
                sensor.node.rotation=sensor.node.rotation*rotation
        elif a!=0 or t!=len(actions)-1:
            raise ValueError(f"Unexpected action {a}")
    poses.append(agent.get_state().position.copy())
    return images,hist,frames,np.asarray(poses),distance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stride", type=int, default=10)
    args = p.parse_args()
    root = args.root.resolve()
    src = root/"checkout/beliefmapnav_failure_research/scripts"
    sys.path.insert(0, str(src))
    import habitat_sim as hs
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import run_config

    if hs.__version__.split("+")[0] != "0.2.5":
        raise RuntimeError("Historical Habitat-Sim required")
    args.out.mkdir(exist_ok=False, parents=True)
    image_root = args.out/"frames"
    image_root.mkdir()
    index = {r["episode_uid"]: r for r in geo.read_csv(root/"data/episode_master_index.csv")}
    selected = json.loads(args.ids.read_text())
    if len(selected) != len(set(selected)) or not all(index[u]["failure_reason"]!="did_not_fail" for u in selected):
        raise ValueError("Duplicate/invalid selection")
    controls = [u for u,r in index.items() if r["scene_id"]=="bxsVRursffK" and r["target_category"]=="chair" and r["failure_reason"]=="did_not_fail"]
    ids = sorted(set(selected+controls), key=lambda u:(u.split(":")[0]!="bxsVRursffK",u.split(":")[0],int(u.split(":")[1])))
    timeline = load_lines(root/"diagnostics/module_events_02/timeline.jsonl.gz")
    info = load_lines(root/"diagnostics/full_opportunities_01/episodes.jsonl")
    versions = dict(habitat=hs.__version__,opencv=cv2.__version__,numpy=np.__version__,gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),python=sys.executable)
    meta = dict(selected=selected,controls=controls,versions=versions,sha256={str(path):geo.checksum(path) for path in [Path(__file__),args.ids,src/"probe_semantic_windows.py",src/"probe_action_geometry.py",src/"probe_habitat_motion.py"]})
    (args.out/"launch.json").write_text(json.dumps(meta,indent=2))
    cache = None
    engine = None
    start = time.monotonic()
    for uid in ids:
        row = index[uid]
        steps = timeline[uid]["rows"]
        actions = [s["action"] for s in steps]
        n = len(actions)
        assert n==len(info[uid]["cached_distance_trace_m"])-1==int(row["action_print_count"])
        run, flat, cfg_ref = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep, mesh, goalkey, groups, data_sha = geo.episode_geometry(row,run)
        all_goals = geo.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][goalkey]
        goals = [g for g in all_goals if g["view_points"]]
        specs, camera, tilt = sem.camera_and_actions(hs,flat)
        cfg,_ = motion.create_config(hs,row,ep,mesh,run,flat)
        key = (str(mesh.resolve()),str(Path(cfg.sim_cfg.scene_dataset_config_file).resolve()),json.dumps(camera,sort_keys=True),
               json.dumps(tilt,sort_keys=True),run["allow_sliding"],cfg.agents[0].height,cfg.agents[0].radius)
        if key != cache:
            if engine:
                engine.close()
            cache=key
            cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
            cfg.sim_cfg.gpu_device_id=0
            depth=hs.CameraSensorSpec()
            depth.uuid,depth.sensor_type,depth.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
            depth.resolution,depth.position,depth.orientation,depth.hfov=specs[0].resolution,specs[0].position,specs[0].orientation,specs[0].hfov
            cfg.agents[0].sensor_specifications=specs+[depth]
            engine=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        table_path=mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt"))
        table=sem.semantic_table(table_path)
        mapping=sem.goal_mapping(engine.semantic_scene,table,goals,row["target_category"])
        goalids=[r["semantic_id"] for r in mapping["goals"]]
        trace=info[uid]["cached_distance_trace_m"][:-1]
        near=int(np.argmin(trace))
        endstep=n-1
        first_candidate=next((s["policy_step"] for s in steps if "detected_candidate_print" in s["derived_signals"]),None)
        chosen=set(range(0,n,args.stride))|{near,endstep}
        if first_candidate is not None:
            chosen.add(first_candidate)
        views=np.concatenate([g[2] for g in groups])
        # Geometry of each view is pixel-independent; this screen samples fixed-time and diagnostic anchors.
        rgb,hist,frames,poses,distance=observe(hs,engine,ep,actions,chosen,views,tilt)
        metrics=json.loads(row["metrics_json"])
        pilot=dict(terminal_env_distance_m=metrics["distance_to_goal"],last_pre_env_distance_m=metrics["distance_to_goal"]+metrics["distance_to_goal_reward"])
        end=sem.endpoint(poses,distance,row,pilot)
        tally={t:sum(h.get(i,0) for i in goalids) for t,h in hist.items()}
        best=max(sorted(chosen),key=tally.get)
        anchors={"sample_max_visible":best,"closest":near,"terminal":endstep}
        if first_candidate is not None:
            anchors["first_candidate_log"]=first_candidate
        # Check the next non-identical sampled peak, plus beanbag when this is an official goal.
        separated=[t for t in chosen if abs(t-best)>=12]
        if separated:
            anchors["separated_max"]=max(sorted(separated),key=tally.get)
        beans=[g["semantic_id"] for g in mapping["goals"] if "bean" in str(g["raw_category"]).lower()]
        if beans:
            anchors["sample_max_bean"]=max(sorted(chosen),key=lambda t:sum(hist[t].get(i,0) for i in beans))
        ana=sorted(set(anchors.values()))
        del rgb,hist,frames
        # Add same-trajectory decoys; neighboring frames get an explicit chance to reject identity.
        checks=sorted({s for t in ana for s in (max(0,t-1),t,min(endstep,t+1))})
        labels,depths={},{}
        rgb,hist,frames,_,_=observe(hs,engine,ep,actions,checks,views,tilt,retain_labels=labels,retain_depth=depths)
        original={t:sem.archived_panel(cv2,Path(row["image_dir"])/f"{t}.jpg",camera) for t in checks}
        results=[]
        for t in ana:
            # Adjacent held positions can repeat visually, so also use temporally separated controls.
            alternatives=sorted({s for s in (max(0,t-1),t,min(endstep,t+1),ana[0],ana[-1])})
            decoy=sem.compare_window(cv2,alternatives,original,rgb)[t]
            counts=sem.historical_pixels(hist[t],table,mapping,end["aligned"],decoy["aligned"])
            report=dict(t=t,roles=[k for k,v in anchors.items() if v==t],source_line=steps[t]["action_line"],
                        action=actions[t],mode=steps[t]["mode"],events=steps[t]["events"],signals=steps[t]["derived_signals"],
                        distance_m=frames[t]["pre_distance_m"],camera=frames[t]["sensor_position"],
                        camera_wxyz=frames[t]["sensor_rotation_wxyz"],pre_xyz=frames[t]["pre_xyz"],
                        frame=decoy["source"],image_sha256=decoy["sha256"],
                        absolute_match=decoy["absolute_match_passed"],aligned=decoy["aligned"],
                        mae=decoy["masked_errors"]["mae"],p95=decoy["masked_errors"]["p95"],
                        wrong_margin=decoy["best_wrong_minus_own_mae"],historical=counts,replay_instances=[])
            for sid in goalids:
                m=labels[t]==sid
                y,x=np.where(m)
                if not x.size:
                    continue
                z=depths[t][m]
                report["replay_instances"].append(dict(id=sid,name=table[sid]["category"],px=int(x.size),
                    xyxy=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],depth_p10=float(np.percentile(z,10)),
                    depth_median=float(np.median(z))))
            if counts and counts["target_pixels"]>0:
                name=f"{uid.replace(':','_')}_{t}"
                assert cv2.imwrite(str(image_root/(name+".png")),cv2.cvtColor(rgb[t],cv2.COLOR_RGB2BGR))
                # sparse, 16-bit PNG with only legal goal instance IDs for independent box-mask overlap
                assert cv2.imwrite(str(image_root/(name+"_mask.png")),np.where(np.isin(labels[t],goalids),labels[t],0).astype(np.uint16))
                report["rendered_stem"]=name
            results.append(report)
        out=dict(uid=uid,control=uid in controls,category=row["target_category"],mapping=mapping,goals_key=goalkey,geometry=end,
            source_config=cfg_ref,dataset_sha256=data_sha,actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
            trace_first=steps[0]["action_line"],terminal=n-1,stride=args.stride,screened=len(chosen),
            sample_visible_rendered=sum(v>0 for v in tally.values()),screen_px=[[t,tally[t]] for t in sorted(chosen)],
            source=row["stdout_path"],table=str(table_path),table_sha256=geo.checksum(table_path),
            selected=results)
        with (args.out/"observations.jsonl").open("a",encoding="utf-8") as f:
            print(json.dumps(out,ensure_ascii=False,allow_nan=False),file=f)
        print(f"FINISHED {uid} {len(results)} anchors; best simulated px={tally[best]}; elapsed={time.monotonic()-start:.1f}",flush=True)
    if engine:
        engine.close()
    (args.out/"done.json").write_text(json.dumps(dict(records=len(ids),elapsed_s=time.monotonic()-start)))


if __name__=="__main__":
    main()
