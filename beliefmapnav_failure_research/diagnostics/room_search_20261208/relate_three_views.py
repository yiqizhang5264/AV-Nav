"""Count the identical bed and toilet instances across the three p53 diagnostic views."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import habitat_sim as hs
import numpy as np


def main(root, routes, output):
    sys.path.insert(0, str(root/"scripts"))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from restore_native_sensor_snapshot import apply
    from replay_full_opportunities import run_config, check_start
    index = {r["episode_uid"]: r for r in geo.read_csv(root/"data/episode_master_index.csv")}
    results = {}
    scene_sources = {}
    for ep_id, t in [(49,160),(50,386),(91,317)]:
        uid = f"p53SfW6mjZe:{ep_id}"
        row = index[uid]
        run, flat, cfg_source = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep, mesh, key, _, data_sha = geo.episode_geometry(row,run)
        specs, camera, tilt = sem.camera_and_actions(hs,flat)
        cfg,_ = motion.create_config(hs,row,ep,mesh,run,flat)
        cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
        cfg.sim_cfg.gpu_device_id = 0
        cfg.agents[0].sensor_specifications = specs
        annotations = mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt"))
        table = sem.semantic_table(annotations)
        data = geo.load_dataset(Path(row["dataset_file"]))[0]
        with hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents)) as eng:
            for category,sid in [("bed",194),("toilet",202)]:
                catkey = key.rsplit("_",1)[0]+"_"+category
                goals = [g for g in data["goals_by_category"][catkey] if g["view_points"]]
                identities = sem.goal_mapping(eng.semantic_scene,table,goals,category)
                if not identities["aligned"] or sid not in [g["semantic_id"] for g in identities["goals"]]:
                    raise ValueError(f"Failed identity {uid}, {sid}")
            hist = geo.read_actions(row)
            record = json.loads((routes/f"p53SfW6mjZe_{ep_id}.json").read_text()) if ep_id!=49 else {}
            trials = ["selected","alternative"] if record else ["historical"]
            results[uid] = {}
            for name in trials:
                if max(check_start(eng,ep)) > 1e-5:
                    raise ValueError("Start pose mismatch")
                ag = eng.get_agent(0)
                for act in hist[:t]:
                    apply(ag,act,tilt)
                if record:
                    root_rgb = eng.get_sensor_observations()["rgb"]
                    if hashlib.sha256(np.ascontiguousarray(root_rgb).tobytes()).hexdigest()!=record["root_rgb_sha"]:
                        raise ValueError("Archived branch camera pixels differ")
                    route = record["arms"][name]
                    steps = route["steps"]
                    begin = route["arrival"]
                else:
                    steps = [{"action":None,"k":0}]
                    begin = 0
                readings = []
                for s in steps:
                    if s["k"]>=begin:
                        obs = eng.get_sensor_observations()
                        lab = obs["semantic"]
                        readings.append(dict(k=s["k"],bed_194=int(np.count_nonzero(lab==194)),
                            toilet_202=int(np.count_nonzero(lab==202)),xyz=ag.get_state().position.tolist()))
                    if s["action"] is not None:
                        apply(ag,s["action"],tilt)
                results[uid][name] = readings
            scene_sources[uid] = dict(dataset_sha256=data_sha,config=cfg_source,
                region_bed_194=table[194]["region"],region_toilet_202=table[202]["region"],
                annotation_sha256=geo.checksum(annotations),resolution=[camera["width"],camera["height"]])
    with output.open("x") as stream:
        json.dump(dict(sources=scene_sources,observations=results),stream,indent=2)
    for uid,arms in results.items():
        for name,views in arms.items():
            print(uid,name,len(views),*[max(v[k] for v in views) for k in ["bed_194","toilet_202"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["root","routes","output"]:
        p.add_argument(n,type=Path)
    a=p.parse_args()
    main(a.root.resolve(),a.routes.resolve(),a.output)
