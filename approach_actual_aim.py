"""At a real goal-handoff state compare the original trajectory, navmesh guidance to its aim, and legal Oracle."""
import argparse
import csv
import json
from pathlib import Path
import sys
import habitat_sim as hs
import numpy as np

from room_route_oracle import geodesic,world
from route_goal_oracle import plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","arm","lineage","out"):p.add_argument(k,type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.root/"scripts"))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from replay_full_opportunities import check_start,run_config
    from verify_full_opportunities import path_efficiency
    from probe_aa_source_instances import policy_pose
    from restore_native_sensor_snapshot import apply
    events=[json.loads(l) for l in (a.arm/"fork.jsonl").read_text().splitlines()]
    actions=[r for r in events if r.get("event")=="action"]
    line=json.loads(a.lineage.read_text())
    epc,=line["epochs"]; start=epc["start"]
    uid=line["uid"]; aim=np.array(epc["aim"])
    obj,=epc["matches_unique_ids"]
    with (a.root/"data/episode_master_index.csv").open() as f:
        row=next(r for r in csv.DictReader(f) if r["episode_uid"]==uid)
    run,flat,_=run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep,mesh,_,groups,_=geo.episode_geometry(row,run)
    views=np.concatenate([g[2] for g in groups]); own,=[g[2] for g in groups if int(g[1])==obj]
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    eng=hs.Simulator(cfg)
    ag=eng.get_agent(0);pf=eng.pathfinder
    remaining=500-start;radius=flat["habitat.task.measurements.success.success_distance"]
    records=[]
    try:
        for method in ["same_aim_navmesh","lawful_view_oracle"]:
            assert max(check_start(eng,ep))<1e-5
            pos=ag.get_state().position.copy()
            initial=geodesic(pf,pos,views);length=0.
            for r in actions[:start]:
                if r["applied"] in [1,2,3]:ag.act(r["applied"])
                after=ag.get_state().position.copy();length+=float(np.linalg.norm(after-pos));pos=after
            assert np.linalg.norm(policy_pose(ep,pos)[:2]-actions[start]["robot_xy"])<3e-5
            origin=pos.tolist(); origin_legal=geodesic(pf,pos,views)
            point=world(ep,aim,pos[1]);snapped=pf.snap_point(point)
            path=hs.ShortestPath();path.requested_start=pos;path.requested_end=snapped
            assert pf.find_path(path)
            points=np.array(path.points)
            if method=="same_aim_navmesh":
                follower=hs.GreedyGeodesicFollower(pf,ag,.25,stop_key=0)
                instructions=None
            else:
                instructions,n=plan(ag,pf,own,radius,remaining-1)
                assert instructions is not None
            seq=[]
            last=float("inf")
            for j in range(remaining):
                rho=float(np.linalg.norm(policy_pose(ep,pos)[:2]-aim))
                if instructions is not None:
                    cmd=instructions[j] if j<len(instructions) else 0;reason="oracle"
                elif rho<1.:
                    cmd=0 if rho<=.6 or abs(rho-last)<.1 else 1;last=rho;reason="deployed_near_rule"
                else:
                    cmd=follower.next_action_along(snapped);last=rho;reason="oracle_navmesh_to_policy_point"
                seq.append(dict(t=start+j,cmd=cmd,reason=reason,pre_xyz=pos.tolist(),rho=rho,legal_m=geodesic(pf,pos,views)))
                if cmd==0:break
                ag.act(cmd);after=ag.get_state().position.copy();length+=float(np.linalg.norm(after-pos));pos=after
            distance=geodesic(pf,pos,views)
            success=int(seq[-1]["cmd"]==0 and distance<radius)
            records.append(dict(method=method,root_t=start,root_xyz=origin,root_legal_m=origin_legal,aim=aim.tolist(),
                                world_floor_aim=point.tolist(),aim_snap_xyz=snapped.tolist(),aim_snap_m=float(np.linalg.norm(point-snapped)),
                                aim_geodesic_m=float(path.geodesic_distance),aim_geodesic_waypoints=points.tolist(),
                                states_examined=n if instructions is not None else None,seq=seq,steps=start+len(seq),
                                distance_m=distance,success=success,spl=path_efficiency(initial,distance,length,success)["spl"],full_path_m=length))
    finally:
        eng.close()
    with a.out.open("x") as f:json.dump(records,f,indent=1)
    print([(r["method"],r["steps"],r["distance_m"],r["success"]) for r in records])


if __name__=="__main__":main()
