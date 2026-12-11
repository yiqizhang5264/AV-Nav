"""Evaluate newly observed legal-instance surfaces with native semantic rerendering.

Use this as an offline endpoint only; no semantic output from here may influence
pose forecasts. All three archived fingerprints must match at each endpoint.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import source_views as collector
from summarize_source_views import identified


def checksum(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def cells(xyz, edge):
    coords=np.ascontiguousarray(np.floor(xyz/edge).astype(np.int32))
    return np.unique(coords.view(np.dtype((np.void,12))).reshape(-1))


def cloud(obs, sensor, inst, focal):
    depth=obs["depth"].squeeze()
    y,x=np.where((obs["sem"].squeeze()==inst)&np.isfinite(depth)&(depth>0))
    d=depth[y,x].astype(float)
    if not len(d):
        return np.empty((0,3))
    cam=np.column_stack(((x+.5-320)*d/focal,(240-y-.5)*d/focal,-d))
    return cam@quat.as_rotation_matrix(sensor.rotation).T + sensor.position


def snapshot(sim, b):
    obs=sim.get_sensor_observations()
    legal_counts={s:int(np.sum(obs["sem"].squeeze()==int(s))) for s in b["legal_pixels"]}
    if (checksum(collector.rgb_only(obs))!=b["rgb_sha256"] or checksum(obs["depth"])!=b["depth_sha256"]
            or legal_counts!=b["legal_pixels"]):
        raise ValueError("Renderer RGB/depth/instance-count identity mismatch")
    return obs


def trial(sim, raw, row):
    agent=sim.get_agent(0)
    collector.set_start(agent,row)
    for _ in range(raw["prefix"][-1]["right_turns"]):
        agent.act(3)
    state=agent.get_state()
    anchor=snapshot(sim,raw["branches"]["stay"])
    focal=320/np.tan(np.deg2rad(79/2))
    ids=[int(s) for s in raw["branches"]["stay"]["legal_pixels"]]
    reference={}
    for inst in ids:
        pts=cloud(anchor,state.sensor_states["depth"],inst,focal)
        reference[inst] = (cKDTree(pts) if len(pts) else None, [cells(pts,e) for e in (.02,.05)])
    branches={}
    for name,b in raw["branches"].items():
        agent.set_state(state,True)
        for action in b["commands"]:
            agent.act(action)
        obs=snapshot(sim,b)
        pose=agent.get_state().sensor_states["depth"]
        measured={}
        for inst in ids:
            if not b["legal_pixels"][str(inst)]:
                continue
            pts=cloud(obs,pose,inst,focal)
            nearest,ref_cells=reference[inst]
            vox=[cells(pts,e) for e in (.02,.05)]
            n_distant=len(pts) if nearest is None else int(np.sum(nearest.query(pts)[0]>.03))
            measured[str(inst)]=dict(visible_pixels=b["legal_pixels"][str(inst)],valid_depth_pixels=len(pts),
                pixels_farther_than_3cm_from_source=n_distant,visible_voxels=[len(c) for c in vox],
                new_voxels=[len(np.setdiff1d(c,ref,assume_unique=True)) for c,ref in zip(vox,ref_cells)])
        if name=="stay" and any(any(v["new_voxels"]) or v["pixels_farther_than_3cm_from_source"] for v in measured.values()):
            raise ValueError("Reference itself has spurious novelty")
        branches[name]=dict(planned_pose_reached=b["achieved"],real_legal_instances=measured,
                            verified_rgb_sha256=b["rgb_sha256"],verified_depth_sha256=b["depth_sha256"])
    return dict(uid=raw["row_sha256"],source_instance=identified(raw["branches"]["stay"]),
                source_cue_right_turns=raw["prefix"][-1]["right_turns"],branches=branches)


def main(a):
    base=json.loads((a.run/"protocol.json").read_bytes())
    if not(a.run/"complete.json").exists():
        raise ValueError("Incomplete source run")
    man=json.loads(a.manifest.read_bytes())
    if hashlib.sha256(a.manifest.read_bytes()).hexdigest()!=base["manifest_sha256"]:
        raise ValueError("Unmatched manifest")
    inv={r["scene"]:r for r in man["inventory"]}
    rows=base["samples"]
    original={r["row_sha256"]:r for r in map(json.loads,(a.run/"outcomes.jsonl").read_bytes().splitlines())}
    if len(original)!=len(rows):
        raise ValueError("Missing source rows")
    a.out.mkdir(parents=True,exist_ok=False)
    n=0
    with (a.out/"rows.jsonl").open("x",buffering=1) as f:
        for scene in dict.fromkeys(r["scene"] for r in rows):
            sim=None
            try:
                for r in (v for v in rows if v["scene"]==scene):
                    raw=original[r["row_sha256"]]
                    if not raw["acquired"]:
                        record=dict(uid=r["row_sha256"],acquired=False)
                    else:
                        if sim is not None and collector.free_gpu_mib(a.gpu)<a.floor_mib:
                            sim.close()
                            sim=None
                        if sim is None:
                            collector.wait_for_memory(a.gpu,a.start_mib)
                            sim=collector.build_sim(inv[scene],a.gpu)
                        record=trial(sim,raw,r)
                        record["acquired"]=True
                        n+=len(record["branches"])
                    f.write(json.dumps(record,allow_nan=False)+"\n")
            finally:
                if sim is not None:
                    sim.close()
    collector.dump(a.out/"complete.json",dict(episodes=len(rows),verified_rendered_branches=n,manifest=base["manifest_sha256"],
        raw_run=str(a.run),cell_edges_m=[.02,.05],origin="Habitat world origin; +Y up; optical camera -Z; positive-Z depth, half-pixel centres; reference is the first YOLO cue view, not full traversal; count observed cells, not exact physical surface area."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path); p.add_argument("manifest",type=Path); p.add_argument("out",type=Path)
    p.add_argument("--gpu",type=int,default=2);p.add_argument("--start-mib",type=int,default=6144);p.add_argument("--floor-mib",type=int,default=2048)
    a=p.parse_args()
    runtime=json.loads((collector.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json").read_text())
    sys.path[:]=[str(collector.DEPLOY),*filter(None,runtime["paths"])]
    import numpy as np
    import habitat_sim as hs
    import quaternion as quat
    from scipy.spatial import cKDTree
    collector.hs,collector.np=hs,np
    collector.check(hs.__version__.split("+")[0]=="0.2.5","Historical Habitat binary not loaded")
    main(a)
