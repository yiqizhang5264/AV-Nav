"""Measure actual early approach to the map neighbourhood in the original action tape."""
import argparse
from pathlib import Path
import json
import numpy as np
import habitat_sim as hs

import probe_action_geometry as geo
import probe_habitat_motion as motion
from replay_full_opportunities import run_config
from room_fork_policy import read_tape


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("markers",type=Path)
    p.add_argument("geometry",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    raw=json.loads(a.markers.read_text())
    rows={r["episode_uid"]:r for r in geo.read_csv(a.root/"data/episode_master_index.csv")}
    report={}
    for uid,rec in raw["cases"].items():
        row=rows[uid]
        fork=json.loads((a.geometry/(uid.replace(":","_")+".json")).read_text())
        run,flat,cfgref=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep,mesh,_,groups,ds=geo.episode_geometry(row,run)
        cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
        if ds!=fork["dataset_sha256"] or cfgref["extracted_block_sha256"]!=fork["config"]["extracted_block_sha256"]:
            raise ValueError("data version does not match route reconstruction")
        sim=hs.Simulator(cfg)
        tape=read_tape(a.root,uid); actions=[r[1] for r in tape]
        poses=motion.run_motion(sim,ep,actions)
        xyz=poses[rec["gate"]]
        if not np.allclose(xyz,fork["root_xyz"],atol=1e-5,rtol=0): raise ValueError("fork posture differs")
        alt=fork["arms"]["alternative"]
        to_frontier=geo.distance_query(hs,sim.pathfinder,np.array([alt["snapped_xyz"]],dtype=np.float32))
        to_object=geo.distance_query(hs,sim.pathfinder,np.concatenate([g[2] for g in groups]))
        distances=np.asarray([to_frontier(x) for x in poses],float)
        legal=np.asarray([to_object(x) for x in poses],float)
        if abs(legal[-1]-json.loads(row["metrics_json"])["distance_to_goal"])>0.002:
            raise ValueError("terminal geodesic distances do not match")
        samples=[]
        for t,u in rec["summary"]["single_unambiguous_chosen_any_room"]["intervals"]:
            end=u+1
            length=float(np.linalg.norm(np.diff(poses[t:end+1],axis=0),axis=1).sum())
            samples.append(dict(first=t,last=u,terminal_observation=end,actions=actions[t:end],
                       path_m=length,geodesic_to_gate_candidate_start_m=distances[t],
                       geodesic_to_gate_candidate_end_m=distances[end],
                       min_within_m=float(distances[t:end+1].min()),
                       distance_to_legal_goal_start_m=legal[t],distance_to_legal_goal_end_m=legal[end]))
        start=rec["summary"]["single_unambiguous_any_marker"]["first"]
        near=start+int(np.argmin(distances[start:]))
        report[uid]=dict(intervals=samples,marker_first=start,t_gate=rec["gate"],
                 gate_candidate_xy=alt["policy_xy"],gate_candidate_world_xyz=alt["snapped_xyz"],
                 closest_step_to_candidate_since_first=near,closest_m=float(distances[near]),
                 gate_distance_to_candidate_m=float(distances[rec["gate"]]),
                 distance_at_termination_m=float(distances[-1]),end_legal_distance_m=float(legal[-1]))
        sim.close()
    with a.out.open("x") as f:
        json.dump(dict(episodes=report,markers_sha256=geo.checksum(a.markers),program_sha256=geo.checksum(Path(__file__))),f,indent=2)


if __name__=="__main__":
    main()
