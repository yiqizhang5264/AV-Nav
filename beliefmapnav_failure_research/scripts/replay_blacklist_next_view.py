"""Execute one factual or admitted action from the same certified prefix; measure the next view."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from replay_blacklist_pointnav import read


def metrics(pixels_by_id, goal_ids, watched, n):
    if n <= 0 or watched not in goal_ids or sum(pixels_by_id.values()) != n:
        raise ValueError("Invalid semantic frame size, histogram or target identity")
    counts = {str(k):int(pixels_by_id.get(k,0)) for k in goal_ids}
    total = sum(counts.values())
    return dict(total_pixels=n,legal_pixels=total,legal_fraction=total/n,
                instance_pixels=counts,watched_pixels=counts[str(watched)],watched_fraction=counts[str(watched)]/n)


def fingerprint(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def run(args, arm, selected, prior, net, rows):
    import cv2
    import habitat_sim as hs
    import numpy as np
    import probe_aa_source_instances as sources
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from run_aa_sentinel import indexed
    from build_episode_index import checksum

    t=net["t"]
    suffix=net["factual"][-1]
    factual,admitted=suffix["recorded"],net["admitted_action"]
    if (net["status"]!="matched_control_and_reset_treatment" or suffix["t"]!=t
            or factual!=suffix["action"] or factual!=rows[t]["action"]
            or any(a not in (1,2,3) for a in (factual,admitted))
            or t+1>=len(rows) or net["semantic_report_sha256"]!=checksum(args.semantic_report)):
        raise ValueError("Missing externally verified one-step motor pair or linked semantics")
    row=dict(indexed(args.root.resolve(),selected["uid"]),source_root=str(arm/"workspace"))
    flat,block=geo.extract_config(arm/"stderr.log")
    settings=geo.settings(arm/"stderr.log")
    ep,mesh,goal_key,groups,dataset_hash=geo.episode_geometry(row,settings)
    if (dataset_hash!=selected["dataset_sha256"] or goal_key!=selected["goals_key"]
            or prior["L_config_block_sha256"]!=block["extracted_block_sha256"]):
        raise ValueError("Dataset or resolved camera/episode configuration changed")
    viewpoints=np.concatenate([v for _,_,v in groups])
    goals=geo.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][goal_key]
    valid=[goals[i] for i,_,_ in groups]
    ids=sorted(int(g["object_id"]) for g in valid)
    tabpath=mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt"))
    if checksum(tabpath)!=prior["table_sha256"]:
        raise ValueError("Semantic annotations changed")
    table=sem.semantic_table(tabpath)
    specs, camera, tilt=sem.camera_and_actions(hs,flat)
    cfg,_=motion.create_config(hs,row,ep,mesh,settings,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=args.sim_gpu
    cfg.agents[0].sensor_specifications=specs
    times=[t,t+1]
    prefix=[r["action"] for r in rows[:t]]
    reference=[v for v in prior["results"] if v["step"]==t and not v["reasons"]]
    if not reference:
        raise ValueError("Missing prior certified semantics at branch onset")
    branches={}
    panel={}
    label_id=args.instance
    for name,action in (("factual",factual),("admitted",admitted)):
        labels={}
        engine=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        try:
            mapping=sem.goal_mapping(engine.semantic_scene,table,valid,row["target_category"])
            if not mapping["aligned"] or mapping!=prior["goal_mapping"]:
                raise ValueError("Runtime semantic instances differ from the certified goal mapping")
            # sem.observe queries the before-action view. Its terminal action 0
            # is a sampling placeholder and never calls agent.act(0).
            rgb,hist,frames,_,_=sem.observe(hs,engine,ep,prefix+[action,0],times,viewpoints,tilt,retain_labels=labels)
        finally:
            engine.close()
        current=[]
        for k in times:
            f=frames[k]
            result=metrics(hist[k],ids,label_id,int(labels[k].size))
            result.update(t=k,rgb_sha256=fingerprint(rgb[k]),semantic_sha256=fingerprint(labels[k]),
                          body_xyz=f["pre_xyz"],body_rotation_wxyz=f["body_rotation_wxyz"],
                          camera_xyz=f["sensor_position"],camera_rotation_wxyz=f["sensor_rotation_wxyz"],
                          geodesic_to_any_legal_viewpoint_m=f["pre_distance_m"])
            if f["pre_distance_m"] is None:
                raise ValueError("Legal-viewpoint distance unavailable")
            current.append(result)
        before,after=current
        for ref in reference:
            if (ref["rgb_sha256"]!=before["rgb_sha256"] or
                    any(before["instance_pixels"][str(i["id"])]!=i["visible_instance_pixels"]
                        for i in ref["overlap"]["by_instance"])):
                raise ValueError("Pre-action raw RGB or goal instance counts differ from the aligned archive")
        if before["rgb_sha256"]!=net["frame_checks"][-1]["rgb_sha256"]:
            raise ValueError("Branch onset differs from the PointNav input time")
        xy=sources.policy_pose(ep,before["body_xyz"])
        if not np.allclose(xy[:2],net["frame_checks"][-1]["xy"],rtol=0,atol=2e-6):
            raise ValueError("Branch onset position differs from the certified PointNav input")
        branches[name]=dict(action=action,frames=current,translation_m=math.dist(before["body_xyz"],after["body_xyz"]),
                            legal_pixel_change=after["legal_pixels"]-before["legal_pixels"],
                            geodesic_change_m=after["geodesic_to_any_legal_viewpoint_m"]-before["geodesic_to_any_legal_viewpoint_m"])
        if name=="factual":
            v,=[v for v in rows[t+1]["views"] if v["camera"]==0]
            observed=[*rows[t+1]["xy"],v["gps_body_height"]]
            pose=sources.policy_pose(ep,after["body_xyz"])
            if not np.allclose(pose,observed,rtol=0,atol=3e-6):
                raise ValueError("Factual successor pose differs from the observer")
            exact=v.get("rgb_sha256")
            if exact is not None and after["rgb_sha256"]!=exact:
                raise ValueError("Factual successor RGB differs from recorded raw fingerprint")
            folders=list((arm/"merge_images").iterdir())
            if len(folders)!=1:
                raise ValueError("Expected single-episode debug images")
            originals={k:sem.archived_panel(cv2,folders[0]/f"{k}.jpg",camera) for k in times}
            comparisons=sem.compare_window(cv2,times,originals,rgb)
            panel=dict(raw_expected=exact,raw_matches=None if exact is None else True,
                       recorded_episodic_pose=observed,replayed_episodic_pose=pose.tolist(),
                       jpg_next_vs_onset=comparisons[t+1])
            if exact is None and not comparisons[t+1]["aligned"]:
                raise ValueError("Factual successor lacks both raw match and calibrated JPEG identification")
    f,a=branches["factual"],branches["admitted"]
    if f["frames"][0]!=a["frames"][0]:
        raise ValueError("Different initial images, pose, geometry or semantics across branches")
    af,ff=a["frames"][1],f["frames"][1]
    delta=dict(legal_pixels=af["legal_pixels"]-ff["legal_pixels"],
               legal_fraction_pp=100*(af["legal_fraction"]-ff["legal_fraction"]),
               watched_pixels=af["watched_pixels"]-ff["watched_pixels"],
               geodesic_m=af["geodesic_to_any_legal_viewpoint_m"]-ff["geodesic_to_any_legal_viewpoint_m"],
               body_translation_m=a["translation_m"]-f["translation_m"])
    return dict(uid=selected["uid"],t=t,source_action_prefix_sha256=hashlib.sha256(bytes(prefix)).hexdigest(),
                factual_successor_validation=panel,actions_executed_after_prefix_per_arm=1,
                watched_instance=label_id,legal_instances=ids,branches=branches,admitted_minus_factual=delta,
                scope="One simulated motor action. The trailing zero is a measurement placeholder. "
                "Semantic visibility is an offline outcome; no detector, next policy action or task completion was evaluated.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","arm","semantic_report","pointnav_report","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--sim-gpu",type=int,default=0)
    p.add_argument("--instance",type=int,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    arm=args.arm.resolve()
    sys.path[:]=[str(Path(__file__).resolve().parent),str(arm/"workspace"),
                 *[s for s in read(arm/"historical_runtime.json")["paths"] if s]]
    import habitat_sim
    from build_episode_index import checksum
    from audit_aa_candidate_sources import jsonl
    selected,prior,net=read(arm/"selected.json"),read(args.semantic_report),read(args.pointnav_report)
    trace=arm/"observer.jsonl"
    rows=iter(jsonl(trace))
    header=next(rows)
    if (len({header["uid"],selected["uid"],prior["uid"],net["uid"]})!=1
            or checksum(trace)!=net["trace_sha256"] or checksum(trace)!=prior["source_trace_sha256"]
            or Path(habitat_sim.__file__).resolve()!=Path(selected["package_origins"]["habitat_sim"]).resolve()):
        raise ValueError("Archive identity, simulator or trace mismatch")
    result=run(args,arm,selected,prior,net,list(rows))
    result.update(sha256=dict(observer=checksum(trace),previous_semantics=checksum(args.semantic_report),
                  pointnav_pair=checksum(args.pointnav_report),script=checksum(Path(__file__)),
                  dataset=selected["dataset_sha256"],config=prior["L_config_block_sha256"],
                  semantic_table=prior["table_sha256"]))
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")
    print(result["uid"],result["t"],json.dumps(result["admitted_minus_factual"]))


if __name__=="__main__":
    main()
