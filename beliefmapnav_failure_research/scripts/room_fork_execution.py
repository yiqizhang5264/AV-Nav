"""Measure the actual native PointNav traversal towards each committed frontier."""
import argparse
from pathlib import Path
import json
import numpy as np
import habitat_sim as hs
from habitat.utils.geometry_utils import quaternion_from_coeff, quaternion_rotate_vector

import probe_action_geometry as geo
import probe_habitat_motion as motion
from replay_full_opportunities import run_config
from build_episode_index import results
from room_fork_policy import CASES


def summarize(root,arm):
    data=[json.loads(line) for line in (arm/"fork.jsonl").read_text().splitlines()]
    h=data[0]
    uid=h["uid"]; t=CASES[uid][0]
    if data[-1].get("status")!="natural_terminal": raise ValueError("arm has no natural terminal")
    acts=[r for r in data if r["event"]=="action"]
    if [s["t"] for s in acts]!=list(range(len(acts))): raise ValueError("noncontiguous actions")
    follows=[r for r in data if r["event"]=="follow"]
    committed=[t,*[r["t"] for r in follows]]
    if committed!=list(range(t,committed[-1]+1)): raise ValueError("noncontiguous commitment")
    selection=acts[t]
    aim=np.asarray(selection["aim"])
    row=next(v for v in geo.read_csv(root/"data/episode_master_index.csv") if v["episode_uid"]==uid)
    run,flat,ref=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,_,groups,data_sha=geo.episode_geometry(row,run)
    if data_sha!=json.loads((arm/"selected.json").read_text())["dataset_sha256"]: raise ValueError("wrong ObjectNav episode")
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    sim=hs.Simulator(cfg)
    poses=motion.run_motion(sim,ep,[r["applied"] for r in acts])
    start=np.asarray(ep["start_position"])
    quat=quaternion_from_coeff(ep["start_rotation"])
    # Policy X points forward and policy Y left in the initial agent frame.
    xyz=start+quaternion_rotate_vector(quat,np.array([-aim[1],0.,-aim[0]],dtype=np.float32))
    xyz[1]=poses[t,1]
    dest=np.asarray(sim.pathfinder.snap_point(xyz),dtype=np.float32)
    to_goal=geo.distance_query(hs,sim.pathfinder,np.concatenate([v[2] for v in groups]))
    to_frontier=geo.distance_query(hs,sim.pathfinder,np.asarray([dest],dtype=np.float32))
    _finish=results(arm/"final_result.txt")[0]["metrics"]
    if abs(to_goal(poses[-1])-_finish["distance_to_goal"])>.005: raise ValueError("native final distance disagrees")
    positions=[p for p in poses[t:committed[-1]+2]]
    along=np.asarray([to_frontier(p) for p in positions],float)
    if not np.isfinite(along).all(): raise ValueError("unreachable committed map coordinate")
    length=np.linalg.norm(np.diff(positions,axis=0),axis=1)
    forward=[k for k,s in enumerate(committed) if acts[s]["applied"]==1]
    stop_calls=[r["t"] for r in follows if r["native_pointnav_action"]==0]
    all_legal=[float(to_goal(p)) for p in poses]
    xymax=0.
    for i,r in enumerate(acts):
        local=quaternion_rotate_vector(quat.inverse(),poses[i]-start)
        projected=np.array([-local[2],-local[0]])
        xymax=max(xymax,float(np.linalg.norm(projected-np.asarray(r["robot_xy"]))))
    if xymax>.01:raise ValueError(f"episode GPS reprojection drifted {xymax:.5f}m")
    out=dict(uid=uid,arm=h["arm"],gate=t,last_committed=committed[-1],
             committed_decisions=len(committed),release=[r for r in data if r["event"]=="release"],
             euclidean_at_gate=float(np.linalg.norm(aim-np.asarray(selection["robot_xy"]))),
             goal_xy=aim.tolist(), snapped_xyz=dest.tolist(), xyz_snap_m=float(np.linalg.norm(xyz-dest)),
             geodesic_at_gate_m=float(along[0]),min_geodesic_before_release_m=float(along.min()),
             min_geodesic_at_t=t+int(along.argmin()),geodesic_after_last_action_m=float(along[-1]),
             committed_path_length_m=float(length.sum()),forward_calls=len(forward),
             forward_under_1cm=[t+k for k in forward if length[k]<.01],
             native_pointnav_stop_at=stop_calls,turns=len(committed)-len(forward),
             source_config=ref,max_native_vs_recorded_xy_m=xymax,
             min_legal_m_since_gate=min(all_legal[t:]),end_legal_m=all_legal[-1],
             fork_log_sha256=geo.checksum(arm/"fork.jsonl"),uid_result=_finish)
    sim.close()
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("arm",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    summary=summarize(a.root,a.arm)
    with a.out.open("x") as f:json.dump(summary,f,indent=2)
