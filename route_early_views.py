"""Privileged choice of the closest pre-arrival body state; test all 12 physical yaw views there."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import habitat_sim as hs
import numpy as np

from room_route_oracle import digest,geodesic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","routes","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--original-roots",action="store_true",
                   help="Instead inspect original historical actions up to ep91 t104 or ep50 t233")
    a=p.parse_args()
    a.out.mkdir(exist_ok=False)
    sys.path.insert(0,str(a.root/"scripts"))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    with (a.root/"data/episode_master_index.csv").open() as f:
        idx={r["episode_uid"]:r for r in csv.DictReader(f)}
    if a.original_roots:
        with (a.root/"diagnostics/full_opportunities_01/episodes.jsonl").open() as f:
            selected={"p53SfW6mjZe:91":104,"p53SfW6mjZe:50":233}
            native={}
            for line in f:
                obj=json.loads(line)
                if obj["episode_uid"] in selected:
                    native[obj["episode_uid"]]=obj["cached_distance_trace_m"]
    results=[]
    for path in sorted(a.routes.glob("p*.json")):
        d=json.loads(path.read_text())
        uid=d["uid"]; t=d["t"]; alt=d["arms"]["alternative"]
        anchor=min(alt["steps"][:alt["arrival"]],key=lambda r:r["legal_m"])
        k=anchor["k"]
        row=idx[uid]; original=geo.read_actions(row)
        prefix=original[:t]+[r["action"] for r in alt["steps"][:k]]
        verification_steps=[]
        if a.original_roots:
            t,k=selected[uid],0
            prefix=original[:t]
            verification_steps=[t-8,t-2,t]
        run,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep,mesh,key,groups,_=geo.episode_geometry(row,run)
        views=np.concatenate([g[2] for g in groups])
        ids=[g["semantic_id"] for g in d["goals"]]
        specs,cam,tilt=sem.camera_and_actions(hs,flat)
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
        cfg.sim_cfg.gpu_device_id=0
        cfg.agents[0].sensor_specifications=specs
        e=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        try:
            assert max(check_start(e,ep))<1e-5
            ag=e.get_agent(0)
            rendered={}
            for n in range(len(prefix)+1):
                if n in verification_steps:
                    rendered[n]=e.get_sensor_observations()["rgb"][:,:,:3].copy()
                if n<len(prefix):
                    apply(ag,prefix[n],tilt)
            body=ag.get_state().position.copy()
            dist=geodesic(e.pathfinder,ag.get_state().position,views)
            output=dict(uid=uid,t=t+k,distance_to_legal_m=dist,budget=500-t-k,choice="first minimum lawful-view geodesic before arriving at alternative",yaw=[])
            if a.original_roots:
                originals={n:sem.archived_panel(cv2,Path(row["image_dir"])/f"{n}.jpg",cam) for n in verification_steps}
                verified=sem.compare_window(cv2,verification_steps,originals,rendered)[t]
                assert verified["absolute_match_passed"] and abs(dist-native[uid][t])<.01
                output.update(choice="original historical visit to previously identified frontier vicinity",
                              archived_photo=verified,body=body.tolist(),prefix_sha=digest(np.asarray(prefix,np.uint8)),
                              distance_error_m=abs(dist-native[uid][t]),
                              distance_to_later_bedroom_frontier_m=geodesic(e.pathfinder,body,[alt["snapped_xyz"]]))
            else:
                assert np.linalg.norm(body-anchor["xyz"])<1e-5
                assert abs(dist-anchor["legal_m"])<1e-5
            montage=[]
            for i in range(12):
                if i: apply(ag,2,tilt)
                obs=e.get_sensor_observations()
                rgb,lab=obs["rgb"][:,:,:3],obs["semantic"]
                counts={sid:int(np.sum(lab==sid)) for sid in ids}
                output["yaw"].append(dict(left_turns=i,t=t+k+i,legal_instance_pixels=counts,total_pixels=sum(counts.values()),rgb_sha=digest(rgb)))
                if sum(counts.values()):
                    stem=f"{uid.replace(':','_')}_{t+k+i}"
                    cv2.imwrite(str(a.out/(stem+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(a.out/(stem+"_mask.png")),np.where(np.isin(lab,ids),lab,0).astype(np.uint16))
                montage.append(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(240,180)))
            if not a.original_roots:
                assert output["yaw"][0]["total_pixels"]==anchor["pixels"]
            gap=max(np.linalg.norm(ag.get_state().position-body),0.)
            assert gap<1e-5
            cv2.imwrite(str(a.out/(uid.replace(":","_")+"_sweep.jpg")),np.vstack([np.hstack(montage[i:i+4]) for i in (0,4,8)]))
            results.append(output)
        finally:
            e.close()
    (a.out/"views.json").write_text(json.dumps(results,indent=1))
    print([(r["uid"],r["t"],max(s["total_pixels"] for s in r["yaw"])) for r in results])


if __name__=="__main__":
    main()
