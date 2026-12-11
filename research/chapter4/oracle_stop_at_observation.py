"""Score a counterfactual STOP at each original handoff and physically reached observation endpoint."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from source_pair import HIST,ROOT,digest,save


def measure(meta,seq,camera,local,mods):
    hs,geo,motion,check_start,Hab,Stop,Distance,Success,SPL,Measures=mods
    flat,_=geo.extract_config(Path(meta["provenance_path"]).with_name("stderr.log"))
    settings=geo.settings(Path(meta["provenance_path"]).with_name("stderr.log"))
    ep,mesh,_,groups,dsha=geo.episode_geometry(meta,settings)
    cfg,_=motion.create_config(hs,meta,ep,mesh,settings,flat)
    sim=hs.Simulator(cfg)
    try:
        agent=sim.get_agent(0)
        adapter=SimpleNamespace(pathfinder=sim.pathfinder,get_agent_state=agent.get_state)
        adapter.geodesic_distance=Hab.geodesic_distance.__get__(adapter)
        distance_type=flat["habitat.task.measurements.distance_to_goal.distance_to"]
        lim=flat["habitat.task.measurements.success.success_distance"]
        if distance_type!="VIEW_POINTS":raise ValueError("Unexpected goal representation")
        goals=[SimpleNamespace(view_points=[SimpleNamespace(agent_state=SimpleNamespace(position=p)) for p in g[2]]) for g in groups]
        stop=Stop(sim=adapter,config=SimpleNamespace())
        def reset():
            if max(check_start(sim,ep))>=1e-5:raise ValueError("Incorrect physical start")
            e=SimpleNamespace(goals=goals,_shortest_path_cache=None)
            ms=Measures([Distance(adapter,SimpleNamespace(distance_to=distance_type)),
                         Success(adapter,SimpleNamespace(success_distance=lim)),SPL(adapter,SimpleNamespace())])
            task=SimpleNamespace(measurements=ms,add_perf_timing=lambda *args:None)
            stop.reset(task=task);ms.reset_measures(episode=e,task=task)
            return e,task
        def step(a,e,task):
            if a==0:stop.step(task=task)
            elif a in (1,2,3):agent.act(a)
            elif a not in (4,5):raise ValueError("Unknown action")
            task.measurements.update_measures(episode=e,task=task)
        def values(task):
            return {k:float(v.get_metric()) for k,v in task.measurements.measures.items()}
        e,task=reset()
        for a in seq:step(a,e,task)
        actual=values(task)
        metrics=json.loads(meta["metrics_json"])
        v={k:metrics[k] for k in actual}
        bound=all(abs(x-v[k])<(.01 if k=="distance_to_goal" else 1e-4) for k,x in actual.items())
        result=dict(real_original=actual,archived=v,original_registration=bound,dataset_sha=dsha,success_limit=lim,stops={})
        if not bound:return result
        t=camera["source_t"]
        branches=camera.get("branches",{})
        command_sets={"source_stop":[]}
        for name,b in branches.items():
            if name!="stay" and (b["achieved"] or b["ordinary_stopped"]):command_sets[name]=b["attempted"]
        for name,cmds in command_sets.items():
            e,task=reset()
            for cmd in seq[:t]+cmds:step(cmd,e,task)
            pos=agent.get_state().position.copy()
            goal=branches.get("stay" if name=="source_stop" else name)
            if goal is not None and np.linalg.norm(pos-goal["xyz"])>1e-5:raise ValueError("Wrong view")
            before=values(task)
            step(0,e,task);after=values(task)
            if before["success"] or np.linalg.norm(pos-agent.get_state().position)>1e-8:
                raise ValueError("Counterfactual STOP did not start on the expected live branch")
            result["stops"][name]=dict(t=t+len(cmds),actions=cmds,xyz=pos.tolist(),**after)
        if local.get("steps"):
            d=result["stops"]["source_stop"]["distance_to_goal"]
            result["difference_from_local_source_distance"]=d-local["steps"][0]["legal_distance_m"]
        return result
    finally:sim.close()


def run(a):
    sys.path[:0]=[str(ROOT/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,json.loads(HIST.read_text())["paths"])]
    import habitat_sim as hs,probe_action_geometry as geo,probe_habitat_motion as motion
    from replay_full_opportunities import check_start
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
    from habitat.tasks.nav.nav import StopAction,DistanceToGoal,Success,SPL
    from habitat.core.embodied_task import Measurements
    mods=(hs,geo,motion,check_start,HabitatSim,StopAction,DistanceToGoal,Success,SPL,Measurements)
    plan=json.loads((a.landmarks/"plan.json").read_text())
    a.out.mkdir(exist_ok=False,parents=True)
    save(a.out/"design.json",dict(code=digest(Path(__file__)),registration=digest(a.landmarks/"plan.json"),
        camera_registration=digest(a.views/"design.json"),native={str(o):digest(Path(inspect.getfile(o))) for o in mods[4:]},
        intervention="Use the deployed Habitat StopAction, DistanceToGoal, Success, SPL, and geodesic_distance with the actual pathfinder and anchored original sequence. Reproduce archived terminal first. Intervene with STOP at source and each physically reached camera irrespective of its predicted class, mask or review. Source and endpoint legal distance is offline-only. Pitch changes have no body translation. Rejected terminal checks remain unknown."))
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:meta={r["episode_uid"]:r for r in csv.DictReader(f)}
    wanted={q["uid"] for q in plan["cases"]}
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seq={z["episode_uid"]:[q["action"] for q in z["rows"]] for z in map(json.loads,f) if z["episode_uid"] in wanted}
    counts=defaultdict(Counter)
    for i,c in enumerate(plan["cases"]):
        uid=c["uid"];name=f"{i:03d}_{uid.replace(':','_')}.json"
        camera=json.loads((a.views/name).read_text());local=json.loads((a.local/name).read_text())
        row=measure(meta[uid],seq[uid],camera,local,mods)
        row.update(uid=uid,group=camera["group"],selection=camera["selection"],original_success=camera["original_success"],
                   local_status=local["status"],local_success=local.get("success"))
        counts[row["group"]+"/binding"][str(row["original_registration"])]+=1
        for arm,z in row["stops"].items():
            counts[row["group"]+"/"+row["selection"]+"/"+arm][f'{row["original_success"]}->{int(z["success"])}']+=1
        if local.get("steps") and row["original_registration"]:
            counts["source_STOP_vs_local_conditional"][f'{row["original_success"]}/{int(row["stops"]["source_stop"]["success"])}/{int(local["success"])}']+=1
        save(a.out/name,row)
    save(a.out/"summary.json",dict(registered=len(plan["cases"]),counts=counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("landmarks","views","local","out"):p.add_argument(n,type=Path)
    run(p.parse_args())
