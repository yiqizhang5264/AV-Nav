"""Conditional single-observation object-map admission, with native historical RGB-D and predicted masks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "frames", "detectors", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    deployed = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    named = a.root / "named_review_20261207/semantic"
    src = a.root / "checkout/beliefmapnav_failure_research/scripts"
    wave = a.root / "experiments/aa_wave1_20261203_01"
    hist = json.loads((wave/"arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    sys.path[:] = [str(deployed), str(named), str(src), *[s for s in hist if s]]
    import cv2
    import habitat_sim as hs
    import numpy as np
    from depth_camera_filtering import filter_depth
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from vlfm.utils.geometry_utils import get_fov
    from vlfm.vlm.sam import MobileSAMClient
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from observe_named import observe
    from replay_full_opportunities import run_config
    import gzip
    uid = "p53SfW6mjZe:49"
    assert hs.__version__.split("+")[0] == "0.2.5"
    index = next(r for r in geo.read_csv(a.root/"data/episode_master_index.csv") if r["episode_uid"]==uid)
    with gzip.open(a.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        rows = next(r for r in map(json.loads,f) if r["episode_uid"]==uid)["rows"]
    run, settings, _ = run_config(Path(index["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,groups,_ = geo.episode_geometry(index,run)
    cfg,_ = motion.create_config(hs,index,ep,mesh,run,settings)
    specs,camera,tilt = sem.camera_and_actions(hs,settings)
    prefix = "habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    dep = {k[len(prefix):]:v for k,v in settings.items() if k.startswith(prefix)}
    for k in ["width","height","hfov","position","orientation"]:
        assert dep[k] == camera[k]
    assert dep["normalize_depth"]
    low,high = dep["min_depth"],dep["max_depth"]
    fx = dep["width"]/(2*np.tan(np.deg2rad(dep["hfov"])/2))
    erode = settings["habitat_baselines.rl.policy.object_map_erosion_size"]
    sensor = hs.CameraSensorSpec()
    sensor.uuid,sensor.sensor_type,sensor.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    sensor.resolution,sensor.position,sensor.orientation,sensor.hfov=[dep["height"],dep["width"]],dep["position"],dep["orientation"],dep["hfov"]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    cfg.agents[0].sensor_specifications=specs+[sensor]
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    sampler=MobileSAMClient(port=16683)
    a.out.mkdir(parents=True,exist_ok=False)
    items=json.loads((a.detectors/"result.json").read_text())["results"]
    result=[]
    acts=[r["action"] for r in rows[:160]]
    assert sum(tilt.get(x,0) for x in acts)==0
    try:
        for name,extra in [("t160_original",[]),("t160_right30",[3])]:
            sequence=acts+extra+[0]
            step=len(sequence)-1
            depth={}
            images,*_=observe(hs,eng,ep,sequence,[step],np.concatenate([g[2] for g in groups]),tilt,retain_depth=depth)
            compare=cv2.cvtColor(cv2.imread(str(a.frames/(name+".png"))),cv2.COLOR_BGR2RGB)
            assert np.array_equal(compare,images[step])
            native = depth[step]
            processed=filter_depth((native.clip(low,high)-low)/(high-low),blur_type=None)
            entry=next(r for r in items if r["view"]==name)
            for tag in ["yolov7","bed ."]:
                for i,b in enumerate(entry["detections"][tag]):
                    if b["score"] < (.70 if tag=="yolov7" else .40): continue
                    mask=sampler.segment_bbox(compare,b["bbox_denorm"]).astype(np.uint8)
                    assert mask.sum()==b["mask_pixels"]
                    cs,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
                    img=cv2.drawContours(compare.copy(),cs,-1,(255,0,0),2)
                    assert np.array_equal(img,cv2.cvtColor(cv2.imread(str(a.detectors/b["annotation"])),cv2.COLOR_BGR2RGB))
                    pre=[]
                    for seed in [0,1,2,3,4]:
                        np.random.seed(seed)
                        mapper=ObjectPointCloudMap(erode)
                        mapper.reset()
                        # Body stays level. Rotate/translate the horizontal episodic frame to the current camera
                        # to keep all query distances and the relative FOV invariant. No world coordinates inferred.
                        mapper.update_map("bed",processed,mask,np.eye(4),low,high,fx,fx)
                        mapper.update_explored(np.eye(4),high,get_fov(fx,dep["width"]))
                        has=mapper.has_object("bed")
                        goal=mapper.get_best_object("bed",np.zeros(2)) if has else None
                        pre.append(dict(seed=seed,cloud_points=len(mapper.clouds.get("bed",[])),has_object=has,
                                        relative_goal_xy_m=goal.tolist() if has else None,
                                        rho_m=float(np.linalg.norm(goal)) if has else None))
                    result.append(dict(view=name,detector=tag,index=i,score=b["score"],policy_too_offset=b["too_offset"],
                                       annotation=b["annotation"],depth_sha256=hashlib.sha256(native.tobytes()).hexdigest(),
                                       trials=pre))
    finally:
        eng.close()
    out=dict(condition="Single mask presented to deployed update_map, independently of whether VQA accepts it",
             source_sha=geo.checksum(deployed/"vlfm/mapping/object_point_cloud_map.py"),numeric_frame="yaw-aligned camera frame",
             params=dict(low=low,high=high,fx=fx,erode=erode),results=result)
    with (a.out/"result.json").open("x") as f:
        json.dump(out,f,indent=2)
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    main()
