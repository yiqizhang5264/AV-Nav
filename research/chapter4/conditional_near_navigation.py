"""Replay actual near-controller actions after a single gated cloud handoff; no neural policy or rendering required."""
import argparse
import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from source_pair import digest,HIST,POLICY,ROOT,save


POLICY_SHA="c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d"


def native_conditions():
    f=POLICY/"vlfm/policy/base_objectnav_policy.py"
    if digest(f)!=POLICY_SHA:raise ValueError("Unexpected navigation code")
    tree=ast.parse(f.read_text())
    target,=[v for v in ast.walk(tree) if isinstance(v,ast.If) and ast.unparse(v.test)=="cur_dis_to_goal < 1.0"]
    condition=target.body[0]
    if not isinstance(condition,ast.If) or "self._called_stop = True" not in ast.unparse(condition.body[0]):
        raise ValueError("Native near branch differs")
    return [compile(ast.Expression(t),str(f),"eval") for t in (target.test,condition.test)]


def eligible(row):
    if row["arm"]!="empty":return "comparison_only"
    if row["version"]!=POLICY_SHA:return "other_version"
    if not row["geometry_ok"]:return "unbound_geometry"
    frame=row["frames"].get(str(row["t"]))
    if not frame:return "unbound_source_image"
    if frame["pitch"]!=0:return "nonhorizontal_camera"
    if len(frame["proposals"])!=1:return "nonunique_reproduced_proposal"
    seeds=frame["proposals"][0]["trials"]
    if len(seeds)!=3:return "missing_depth_or_native_trial"
    if not all(s["native"]["reason"]=="non_toilet_near" for s in seeds):return "native_near_gate_not_reproduced"
    if not all(s["without_near_gate"].get("goal") for s in seeds):return "no_surviving_bypass_goal"
    return "test"


def replay_case(row,meta,seq,conditions,modules):
    geo,motion,hs,check_start,rotate=modules
    flat,_=geo.extract_config(Path(meta["provenance_path"]).with_name("stderr.log"))
    settings=geo.settings(Path(meta["provenance_path"]).with_name("stderr.log"))
    ep,mesh,_,groups,_=geo.episode_geometry(meta,settings)
    cfg,_=motion.create_config(hs,meta,ep,mesh,settings,flat)
    engine=hs.Simulator(cfg)
    frame=row["frames"][str(row["t"])]
    try:
        agent=engine.get_agent(0)
        dist=geo.distance_query(hs,engine.pathfinder,np.concatenate([g[2] for g in groups]))
        if max(check_start(engine,ep))>=1e-5:raise ValueError("Episode start differs")
        shortest=dist(agent.get_state().position)
        prefix=0.
        for act in seq[:row["t"]]:
            before=agent.get_state().position.copy()
            if act in (1,2,3):agent.act(act)
            prefix+=float(np.linalg.norm(agent.get_state().position-before))
        state=agent.get_state()
        camera=np.asarray(frame["camera"])
        q=state.rotation
        q_body=np.array([q.w,q.x,q.y,q.z])
        q_delta=min(np.linalg.norm(q_body-frame["rotation"]),np.linalg.norm(q_body+frame["rotation"]))
        xy_error=float(np.linalg.norm(state.position[[0,2]]-camera[[0,2]]))
        actual=dist(state.position)
        if xy_error>.01 or q_delta>.001 or actual is None or abs(actual-row["event"]["current_distance_m"])>.01:
            return dict(status="different_physical_source",xy_error=xy_error,angular_quat_error=q_delta,distance=actual)
        start_position=state.position.copy()
        goal=frame["proposals"][0]["trials"][0]["without_near_gate"]["goal"]
        forward,left,_=goal["camera_xyz"]
        delta=rotate(q,np.array([-left,0.,-forward]))
        goal_xz=(start_position+delta)[[0,2]]
        prev=np.inf
        steps=[]
        travel=0.
        stopping=None
        for t in range(row["t"],min(row["t"]+21,500)):
            pos=agent.get_state().position.copy()
            rho=float(np.linalg.norm(goal_xz-pos[[0,2]]))
            env=dict(cur_dis_to_goal=rho,self=SimpleNamespace(min_distance_xy=prev),np=np)
            if not eval(conditions[0],env):
                return dict(status="needs_full_pointnav",steps=steps,rho=rho)
            stop=bool(eval(conditions[1],env))
            action=0 if stop else 1
            steps.append(dict(t=t,rho_m=rho,action=action,xyz=pos.tolist(),legal_distance_m=dist(pos)))
            if stop:
                stopping=t
                break
            prev=rho
            agent.act(1)
            travel+=float(np.linalg.norm(agent.get_state().position-pos))
        final=dist(agent.get_state().position)
        limit=flat["habitat.task.measurements.success.success_distance"]
        success=stopping is not None and final is not None and final<limit
        return dict(status="conditional_stop" if stopping is not None else "conditional_budget",steps=steps,
                    legal_distance_m=final,success=success,threshold_m=limit,shortest_m=shortest,
                    historical_path_to_prefix_m=prefix,additional_m=travel,
                    spl=shortest/max(shortest,prefix+travel) if success and max(shortest,prefix+travel)>0 else 0.,
                    point_on_visible_depth=goal["on_visible_depth"],visible_id=goal["visible_id"],
                    point_classified_legal=goal["visible_legal"],legal_inventory_complete=row["complete_legal_map"])
    finally:engine.close()


def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((src/"plan.json").read_text())
    protocol=dict(source_sha=digest(src/"plan.json"),code=digest(Path(__file__)),policy=POLICY_SHA,
        include="All empty landmarks with unique native box, confirmed before/post query in historical log, a bound horizontal camera, three near-gate rejections and 3 bypass goals. Never choose on identity, terminal result or legal distance.",
        intervention="Hold seed-0 perceptual goal fixed and give fresh native near controller control, with previous distance infinity. No blacklist, stair interruption or image refresh; full historical remaining budget up to 21 steps, report any branch that requires PointNav.",
        scope="Source-level mechanical counterfactual. The historical episode outcome is observed; simulated local STOPs are conditional and do not estimate full policy SR.")
    f=out/"protocol.json"
    if f.exists():
        if json.loads(f.read_text())!=protocol:raise ValueError("Intervention registration changed")
    else:save(f,protocol)
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as stream:
        meta={z["episode_uid"]:z for z in csv.DictReader(stream)}
    keys={c["uid"] for c in plan["cases"]}
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as stream:
        seq={z["episode_uid"]:[s["action"] for s in z["rows"]] for z in map(json.loads,stream) if z["episode_uid"] in keys}
    sys.path[:0]=[str(ROOT/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,json.loads(HIST.read_text())["paths"])]
    import habitat_sim
    import probe_action_geometry as geo,probe_habitat_motion as motion
    from replay_full_opportunities import check_start
    from habitat.utils.geometry_utils import quaternion_rotate_vector
    modules=(geo,motion,habitat_sim,check_start,quaternion_rotate_vector)
    if habitat_sim.__version__.split("+")[0]!="0.2.5":raise ValueError("Wrong navmesh runtime")
    cond=native_conditions()
    for i,case in enumerate(plan["cases"]):
        uid=case["uid"]
        name=f"{i:03d}_{uid.replace(':','_')}.json"
        output=out/name
        if output.exists():continue
        while not (src/name).is_file():time.sleep(5)
        v=json.loads((src/name).read_text())
        if hashlib.sha256(bytes(seq[uid])).hexdigest()!=v["historical_action_sha"]:
            raise ValueError("Action replay hash differs")
        status=eligible(v)
        result=dict(uid=uid,group=v["arm"],t=v["t"],original_success=v["source_outcome"],
                    original_spl=json.loads(meta[uid]["metrics_json"])["spl"],status=status,source_sha=digest(src/name))
        if status=="test":
            result.update(replay_case(v,meta[uid],seq[uid],cond,modules))
        save(output,result)
        if status=="test":print(uid,result["status"],result.get("success"),flush=True)
    if not (out/"completed.json").exists():save(out/"completed.json",dict(expected=len(plan["cases"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.src,a.out)
