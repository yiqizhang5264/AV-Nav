"""At the first minimum-distance historical pose, render legal left/right rotations and a level camera."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("observations",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.root/"checkout/beliefmapnav_failure_research/scripts"))
    import habitat_sim as hs
    import magnum as mn
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import run_config
    from observe_named import load_lines
    summary=[json.loads(l) for l in a.observations.read_text().splitlines()]
    if len(summary)!=104:
        raise ValueError("All named episodes and 12 controls are required")
    idx={r["episode_uid"]:r for r in geo.read_csv(a.root/"data/episode_master_index.csv")}
    timelines=load_lines(a.root/"diagnostics/module_events_02/timeline.jsonl.gz")
    a.out.mkdir(exist_ok=False,parents=True)
    fig=a.out/"frames"
    fig.mkdir()
    with (a.out/"meta.json").open("x") as f:
        json.dump(dict(script_sha=geo.checksum(Path(__file__)),source_sha=geo.checksum(a.observations),
                        gpu=os.environ["CUDA_VISIBLE_DEVICES"],cutoff_pixels=3072,origin="first native minimum geodesic on original sequence"),f)
    eng=None
    cached=None
    for result in summary:
        u=result["uid"]
        anchor,=[v for v in result["selected"] if "closest" in v["roles"]]
        t=anchor["t"]
        row=idx[u]
        run,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep,mesh,key,groups,dsha=geo.episode_geometry(row,run)
        specs,cam,tilt=sem.camera_and_actions(hs,flat)
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        k=(str(mesh.resolve()),str(Path(cfg.sim_cfg.scene_dataset_config_file).resolve()),json.dumps(cam,sort_keys=True),
           json.dumps(tilt,sort_keys=True),run["allow_sliding"],cfg.agents[0].height,cfg.agents[0].radius)
        if k!=cached:
            if eng:
                eng.close()
            cached=k
            cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
            cfg.agents[0].sensor_specifications=specs
            cfg.sim_cfg.gpu_device_id=0
            eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        ag=eng.get_agent(0)
        init=ag.get_state()
        init.position,init.rotation,init.sensor_states=ep["start_position"],ep["start_rotation"],{}
        ag.set_state(init,True)
        def apply(act):
            if act in (1,2,3):
                ag.act(act)
            elif act in tilt:
                angle=mn.Quaternion.rotation(mn.Deg(tilt[act]),mn.Vector3.x_axis())
                for s in ag._sensors.values():
                    s.node.rotation=s.node.rotation*angle
            else:
                raise ValueError(act)
        prefix=[s["action"] for s in timelines[u]["rows"][:t]]
        for act in prefix:
            apply(act)
        root_state=ag.get_state()
        body=np.asarray(ag.body.object.transformation).copy()
        sensors={uid:np.asarray(sensor.node.transformation).copy() for uid,sensor in ag._sensors.items()}
        def restore():
            ag.body.object.transformation=mn.Matrix4(body)
            for sid,value in sensors.items():
                ag._sensors[sid].node.transformation=mn.Matrix4(value)
        ids=[r["semantic_id"] for r in result["mapping"]["goals"]]
        branches={"original":[], "left30":[2],"right30":[3],"left60":[2,2],"right60":[3,3]}
        pitch=sum(tilt.get(act,0.) for act in prefix)
        if abs(pitch)>.01:
            reset_act=5 if pitch>0 else 4
            n=int(round(abs(pitch/tilt[reset_act])))
            if abs(pitch+n*tilt[reset_act])>.01:
                raise ValueError("No exact discrete return to level")
            branches["level"]=[reset_act]*n
        frames={}
        rows={}
        for name,seq in branches.items():
            if name!="original":
                restore()
            for act in seq:
                apply(act)
            obs=eng.get_sensor_observations()
            rgb=np.ascontiguousarray(obs["rgb"][:,:,:3])
            lab=obs["semantic"]
            px={sid:int((lab==sid).sum()) for sid in ids}
            rows[name]=dict(pixels=sum(px.values()),instances=px,actions=seq,rgb_sha256=digest(rgb),
                            geometry_sha256=digest(lab),body_shift_m=float(np.linalg.norm(ag.get_state().position-root_state.position)))
            frames[name]=(rgb.copy(),np.where(np.isin(lab,ids),lab,0).astype(np.uint16))
        restore()
        reset=eng.get_sensor_observations()
        replay_anchor_counts={str(sid):sum(r["px"] for r in anchor["replay_instances"] if r["id"]==sid) for sid in ids}
        reference_check=all(v==replay_anchor_counts[str(sid)] for sid,v in rows["original"]["instances"].items())
        reset_ok=digest(reset["rgb"][:,:,:3])==rows["original"]["rgb_sha256"] and digest(reset["semantic"])==rows["original"]["geometry_sha256"]
        ok=bool(anchor["historical"] is not None and result["geometry"]["aligned"] and reference_check and reset_ok
                and max(v["body_shift_m"] for v in rows.values())<=1e-5)
        best=max(rows,key=lambda b:rows[b]["pixels"])
        if ok and rows[best]["pixels"]>=3072:
            for branch in dict.fromkeys(["original",best]):
                nm=f"{u.replace(':','_')}_{t}_{branch}"
                rgb,mask=frames[branch]
                if not cv2.imwrite(str(fig/(nm+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)) or not cv2.imwrite(str(fig/(nm+"_mask.png")),mask):
                    raise OSError(nm)
                rows[branch]["rendered_stem"]=nm
        with (a.out/"forks.jsonl").open("a") as f:
            print(json.dumps(dict(uid=u,t=t,source_line=anchor["source_line"],pitch=pitch,best=best,control=result["control"],evidence_eligible=ok,
                             frame_registered=anchor["historical"] is not None,independent_origin_same_instance_counts=reference_check,
                             branch_reset_bit_exact=reset_ok,branches=rows)),file=f)
        print(u,t,ok,best,rows[best]["pixels"],flush=True)
    if eng:
        eng.close()


if __name__=="__main__":
    main()
