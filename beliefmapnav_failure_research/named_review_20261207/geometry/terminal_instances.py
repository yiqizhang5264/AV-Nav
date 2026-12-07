"""Check which instance was reached and test class-level versus instance-specific redirection."""
import argparse
import json
import math
from pathlib import Path
import hashlib

import habitat_sim as hs
import numpy as np
import revocation_branches as pre
import terminal_branches as base
import replay_full_opportunities as replay
from verify_full_opportunities import load_unique, sha256


def distances(engine, groups, position):
    values={}
    for _,obj_id,views in groups:
        path=hs.MultiGoalShortestPath()
        path.requested_start=position
        path.requested_ends=views
        engine.pathfinder.find_path(path)
        values[str(obj_id)]=float(path.geodesic_distance) if math.isfinite(path.geodesic_distance) else None
    return values


def fixed_instance(engine,ep,actions,obj_id,groups,all_views,archive,tol):
    agent=engine.get_agent(0)
    root=agent.get_state()
    goal_views=np.concatenate([v for _,k,v in groups if str(k)==str(obj_id)])
    measure=base.geodesic(engine,goal_views)
    d0=measure(root.position)
    candidates=[]
    for i,v in enumerate(goal_views):
        p=hs.ShortestPath(); p.requested_start=root.position; p.requested_end=v
        if engine.pathfinder.find_path(p):
            candidates.append((float(p.geodesic_distance),i))
    attempts=[]; chosen=None
    max_steps=min(180, archive["max_episode_steps"]-len(actions))
    for init_d,i in sorted(candidates)[:8]:
        agent.set_state(root,reset_sensors=False)
        driver=hs.nav.GreedyGeodesicFollower(engine.pathfinder,agent,goal_radius=.95*tol)
        moves=[]; best=d0; seen={}
        while len(moves)<max_steps:
            state=agent.get_state(); q=state.rotation
            key=(*np.round(state.position,4).tolist(),round(q.w,4),round(q.y,4))
            seen[key]=seen.get(key,0)+1
            if seen[key]>4:
                break
            try:
                m=driver.next_action_along(goal_views[i])
            except hs.errors.GreedyFollowerError:
                break
            if m not in (1,2,3):
                break
            agent.act(m); moves.append(m)
            d=measure(agent.get_state().position); best=min(best,d)
            if d<tol:
                chosen=moves
                break
        attempts.append(dict(view_index=i,initial_m=init_d,steps=len(moves),best_m=best))
        if chosen:
            break
    result=None
    if chosen:
        prefix=actions[:-1]
        result=base.branch_run(engine,ep,prefix+chosen+[0],all_views,archive["cached_distance_trace_m"][:-1],
                    len(prefix),hashlib.sha256(bytes(prefix)).hexdigest(),tol)
        result["instance_distances_m"]=distances(engine,groups,agent.get_state().position)
        if not result["success"] or result["instance_distances_m"][str(obj_id)]>=tol:
            raise ValueError("Continuous replay did not reach the selected specific instance")
    return dict(research_only_target_id=obj_id,initial_m=d0,max_extra_motion=min(180,archive["max_episode_steps"]-len(actions)),
                attempts=attempts,result=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("study","original","extended","output"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    index=load_unique(a.study/"data/episode_master_index.csv")
    native=load_unique(a.study/"diagnostics/full_opportunities_01/episodes.jsonl")
    originals={r["uid"]:r for r in map(json.loads,(a.original/"episodes.jsonl").read_text().splitlines())}
    ex={r["uid"]:r for r in json.loads((a.extended/"extended_terminal.json").read_text())}
    engines=replay.EngineCache(hs); rows=[]
    try:
        for ix,records,err in replay.grouped_steps([index[u] for u in sorted(ex)]):
            if err:
                raise ValueError(err)
            u=ix["episode_uid"]; archive=native[u]; actions=[a for _,a,_ in records]
            eng,ep,views,groups=pre.native_setup(ix,archive,engines,actions)
            root_poses,d=replay.measure_motion(hs,eng,actions[:-1],views)
            inst=distances(eng,groups,root_poses[-1])
            old=originals[u]["terminal_goal"]["annotated_centers_with_legal_views"]["nearest_to_aim_object_id"]
            dest=np.asarray(ex[u]["result"]["terminal_xyz"],dtype=np.float32)
            new_d=distances(eng,groups,dest); tol=archive["radius_m"]
            accepted=[i for i,v in new_d.items() if v is not None and v<tol]
            row=dict(uid=u,original_terminal_instance_distances_m=inst,aim_nearest_center_id=old,
                     class_oracle_accepted_instance_ids=accepted,class_oracle_final_instance_distances_m=new_d,
                     original_height_m=float(root_poses[-1,1]),class_oracle_recovered_height_m=float(dest[1]))
            if str(old) not in accepted:
                row["old_center_instance_intervention"]=fixed_instance(eng,ep,actions,old,groups,views,archive,tol)
            rows.append(row)
    finally:
        engines.close()
    with a.output.open("x") as f:
        json.dump(dict(rows=rows,source_sha256=sha256(Path(__file__))),f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
