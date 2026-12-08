"""Hand the first visually accepted, depth-derived point after an arrival turn to the local controller."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["root","arrivals","scan","detections","out"]:p.add_argument(k,type=Path)
    a=p.parse_args()
    deployed=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    hist=json.loads((a.root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    sys.path[:]=[str(deployed),str(a.root/"checkout/beliefmapnav_failure_research/scripts"),*[s for s in hist if s]]
    import cv2
    import habitat_sim as hs
    import numpy as np
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from depth_camera_filtering import filter_depth
    from probe_aa_selected_point import read_functions,inverse_matches
    from replay_full_opportunities import run_config,check_start
    from restore_native_sensor_snapshot import apply
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from vlfm.utils.geometry_utils import get_fov
    assert hs.__version__.split("+")[0]=="0.2.5"
    det=json.loads((a.detections/"detections.json").read_text())
    verifications=[json.loads(l) for l in (a.detections/"verifications.jsonl").read_text().splitlines()]
    accepted=next((v for v in verifications if v["decision"]=="yes" and not v["too_offset"]),None)
    if accepted is None:raise RuntimeError("No accepted candidate")
    sel=next(v for v in det["rows"] if v["stem"]==accepted["stem"])
    uid=f"p53SfW6mjZe:{sel['episode']}"
    t=sel["t"]
    with (a.root/"data/episode_master_index.csv").open() as f:row=next(v for v in csv.DictReader(f) if v["episode_uid"]==uid)
    run,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,key,groups,_=geo.episode_geometry(row,run)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    dp="habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    params={k[len(dp):]:v for k,v in flat.items() if k.startswith(dp)}
    depth=hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[params["height"],params["width"]],params["position"],params["orientation"],params["hfov"]
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    ag=eng.get_agent(0)
    a.out.mkdir(parents=True,exist_ok=False)
    previous=json.loads((a.arrivals/(uid.replace(":","_")+".json")).read_text())
    scan=json.loads((a.scan/(uid.replace(":","_")+".json")).read_text())
    entry=next(r for r in scan["rows"] if r["t"]==t)
    prev=previous["t"]
    altered=[x["action"] for x in previous["trace"] if "action" in x]+[2]*entry["k"]
    prefix=geo.read_actions(row)[:prev]+altered
    assert len(prefix)==t
    try:
        assert max(check_start(eng,ep))<1e-5
        for act in prefix:apply(ag,act,tilt)
        o=eng.get_sensor_observations()
        rgb=np.ascontiguousarray(o["rgb"][:,:,:3])
        lab=o["semantic"];raw=o["depth"]
        for tag,x in [("rgb",rgb),("depth",raw),("semantic",lab)]:
            assert hashlib.sha256(np.ascontiguousarray(x)).hexdigest()==entry["sha256"][tag]
        pos=ag.get_state().position.copy()
    finally:eng.close()
    mask=cv2.imread(str(a.detections/(entry["stem"]+"_0_mask.png")),cv2.IMREAD_UNCHANGED)
    assert len(sel["retained"])==1 and np.count_nonzero(mask)==sel["retained"][0]["mask_pixels"]
    c,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    annotated=cv2.drawContours(rgb.copy(),c,-1,(255,0,0),2)
    assert hashlib.sha256(annotated).hexdigest()==accepted["contour_sha"]
    pitch=sum(tilt.get(k,0) for k in prefix)
    assert pitch==0
    lo,hi=params["min_depth"],params["max_depth"]
    foc=params["width"]/(2*np.tan(np.radians(params["hfov"])/2))
    erode=flat["habitat_baselines.rl.policy.object_map_erosion_size"]
    depth_norm=filter_depth((raw.clip(lo,hi)-lo)/(hi-lo),blur_type=None)
    tff,_,_=read_functions(deployed/"vlfm")
    xy=np.asarray(entry["xy"])
    matrix=tff(np.array([*xy,params["position"][1]]),entry["heading"],0.,0.)
    valid=cv2.erode(mask*255,None,iterations=erode)>0
    trials=[]
    for s in range(5):
        mapper=ObjectPointCloudMap(erode)
        mapper.reset()
        np.random.seed(s)
        mapper.update_map("toilet",depth_norm,mask,matrix,lo,hi,foc,foc)
        mapper.update_explored(matrix,hi,get_fov(foc,params["width"]))
        count=len(mapper.clouds.get("toilet",[]))
        trial=dict(seed=s,points=count)
        if mapper.has_object("toilet"):
            aim=mapper.get_best_object("toilet",xy)
            cloud=mapper.get_target_cloud("toilet")
            match=cloud[np.max(np.abs(cloud[:,:2]-aim),axis=1)<1e-6]
            proj=[]
            for p3 in np.unique(match[:,:3],axis=0):
                for v in inverse_matches(p3,[(0.,matrix)],foc,valid):
                    u,y=v["u"],v["v"];proj.append(dict(u=u,v=y,observed_instance_id=int(lab[y,u])))
            trial.update(aim_xy=aim.tolist(),selected_point_pixels=proj)
        trials.append(trial)
    cand=dict(uid=uid,t=t,stem=entry["stem"],detector_score=accepted["score"],too_offset=accepted["too_offset"],
              detector_caption=sel.get("dino_caption"),verification_raw=accepted["answer"],mask_metrics=accepted["overlaps"],
              trials=trials)
    assert all("aim_xy" in r for r in trials)
    (a.out/"candidate.json").write_text(json.dumps(cand,indent=2))
    (a.out/"verification.json").write_text(json.dumps(accepted,indent=2))
    route=dict(uid=uid,t=prev,arms={"alternative":dict(steps=[dict(action=k) for k in altered],policy_xy=previous["target_xy"])},
               source_prefix="historical decisions then actual fixed-frontier PointNav, followed by registered yaw observations")
    (a.out/"route.json").write_text(json.dumps(route,indent=2))
    np.savez_compressed(a.out/"obs.npz",rgb=rgb,depth=raw,labels=lab,body=pos,pitch=pitch)
    print(cand,flush=True)


if __name__=="__main__":
    main()
