"""Export four authenticated object masks and native axial depths for conditional cloud probes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","sam","occ","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    wave=a.root/"experiments/aa_wave1_20261203_01"
    hist=json.loads((wave/"arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    smeta=json.loads((wave/"services/sam.json").read_text())
    weight=Path(smeta["weight"])
    sys.path[:]=[str(Path(__file__).parent),str(a.root/"checkout/beliefmapnav_failure_research/scripts"),str(weight.parents[1]),*[s for s in hist if s]]
    import cv2
    import numpy as np
    import habitat_sim as hs
    from vlfm.vlm import sam
    from vlfm.vlm.server_wrapper import image_to_str,str_to_image
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from observe_named import load_lines,observe
    from replay_full_opportunities import run_config
    idx={r["episode_uid"]:r for r in geo.read_csv(a.root/"data/episode_master_index.csv")}
    reqs=[json.loads(l) for l in (a.sam/"records.jsonl").read_text().splitlines()]
    timeline=load_lines(a.root/"diagnostics/module_events_02/timeline.jsonl.gz")
    assert len(reqs)==4 and geo.checksum(weight)=="6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
    a.out.mkdir(exist_ok=False,parents=True)
    sampler=sam.MobileSAM(str(weight))
    metadata=[]
    for rec in reqs:
        uid,t=rec["uid"],rec["t"]
        row=idx[uid]
        run,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep,mesh,key,groups,_=geo.episode_geometry(row,run)
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        specs,camera,tilt=sem.camera_and_actions(hs,flat)
        prefix="habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
        dep={key[len(prefix):]:v for key,v in flat.items() if key.startswith(prefix)}
        for key in ("width","height","hfov","position","orientation"):
            assert dep[key]==camera[key]
        spec=hs.CameraSensorSpec()
        spec.uuid,spec.sensor_type,spec.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
        spec.resolution,spec.position,spec.orientation,spec.hfov=[dep["height"],dep["width"]],dep["position"],dep["orientation"],dep["hfov"]
        cfg.agents[0].sensor_specifications=specs+[spec]
        cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
        cfg.sim_cfg.gpu_device_id=0
        eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        native={}
        try:
            acts=[s["action"] for s in timeline[uid]["rows"][:t]]+[0]
            images,hists,_,_,_=observe(hs,eng,ep,acts,[t],np.concatenate([g[2] for g in groups]),tilt,retain_depth=native)
        finally:
            eng.close()
        nm=f"{uid.replace(':','_')}_{t}"
        archived=cv2.cvtColor(cv2.imread(str(a.occ/"frames"/(nm+".png"))),cv2.COLOR_BGR2RGB)
        assert np.array_equal(archived,images[t])
        mask=sampler.segment_bbox(str_to_image(image_to_str(archived,quality=90)),rec["box"]).astype(np.uint8)
        assert int(mask.sum())==rec["mask_px"]
        c,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        annotated=cv2.drawContours(archived.copy(),c,-1,(255,0,0),2)
        assert hashlib.sha256(annotated.tobytes()).hexdigest()==rec["annotated_sha"]
        np.savez_compressed(a.out/(nm+".npz"),depth_m=native[t],mask=mask)
        metadata.append(dict(uid=uid,t=t,npz=nm+".npz",sha256=geo.checksum(a.out/(nm+".npz")),depth_sensor=dep,
                             source_frame=geo.checksum(a.occ/"frames"/(nm+".png")),annotation_sha256=rec["annotated_sha"]))
    (a.out/"meta.json").write_text(json.dumps(metadata,indent=2))


if __name__=="__main__":
    main()
