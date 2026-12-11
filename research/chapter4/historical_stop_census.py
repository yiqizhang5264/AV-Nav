"""Measure stopping opportunity and observable first-cue policies on original trajectories using native Habitat metrics."""
import argparse
from collections import Counter,defaultdict
import copy
import csv
import fcntl
import gzip
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from historical_handoff_landmarks import accepted_writes
from source_pair import HIST,ROOT,digest,save


RULES=("first_accepted_mask","first_empty_accepted_mask","first_navigate",
       "oracle_legal","oracle_legal_and_fresh_accept","oracle_legal_at_first_or_later_navigate",
       "oracle_legal_and_empty_after_accept")


def one(meta,stages,mods):
    hs,geo,motion,check_start,Hab,Stop,Distance,Success,SPL,Measures=mods
    log=Path(meta["provenance_path"]).with_name("stderr.log")
    flat,_=geo.extract_config(log);settings=geo.settings(log)
    ep,mesh,_,groups,dsha=geo.episode_geometry(meta,settings)
    cfg,_=motion.create_config(hs,meta,ep,mesh,settings,flat)
    engine=hs.Simulator(cfg)
    try:
        agent=engine.get_agent(0)
        if max(check_start(engine,ep))>=1e-5:raise ValueError("Different start")
        adapter=SimpleNamespace(pathfinder=engine.pathfinder,get_agent_state=agent.get_state)
        adapter.geodesic_distance=Hab.geodesic_distance.__get__(adapter)
        dtype=flat["habitat.task.measurements.distance_to_goal.distance_to"]
        if dtype!="VIEW_POINTS":raise ValueError("Unexpected distance type")
        limit=flat["habitat.task.measurements.success.success_distance"]
        nav_ep=SimpleNamespace(goals=[SimpleNamespace(view_points=[SimpleNamespace(agent_state=SimpleNamespace(position=p)) for p in g[2]]) for g in groups],_shortest_path_cache=None)
        distance=Distance(adapter,SimpleNamespace(distance_to=dtype))
        suc=Success(adapter,SimpleNamespace(success_distance=limit));spl=SPL(adapter,SimpleNamespace())
        obs=SimpleNamespace(measurements=Measures([distance,suc,spl]),add_perf_timing=lambda *args:None)
        stop=Stop(sim=adapter,config=SimpleNamespace())
        stop.reset(task=obs);obs.measurements.reset_measures(episode=nav_ep,task=obs)
        triggered={};legal_steps=0;logged_valid=0;logged_disagree=0;distance_disagree=0;passages=0;prev_legal=False
        for t,step in enumerate(stages):
            if step["policy_step"]!=t:raise ValueError("Inconsistent chronological order")
            current=float(distance.get_metric())
            legal=current<limit
            legal_steps+=int(legal)
            if legal and not prev_legal:passages+=1
            prev_legal=legal
            if step["distance_m"] is not None:
                logged_valid+=1
                logged_disagree+=int((step["distance_m"]<limit)!=legal)
                distance_disagree+=int(abs(step["distance_m"]-current)>.01)
            accepted=accepted_writes(step)
            empty=any(q["post"]=="map_post_false" for q in accepted)
            nav=step["mode"]=="navigate"
            conditions=(bool(accepted),empty,nav,legal,legal and bool(accepted),legal and nav,legal and empty)
            rules=[k for k,active in zip(RULES,conditions) if active and k not in triggered]
            if rules:
                # The decision has not yet acted. Evaluate STOP on independent copies
                # of the native metrics; the true trajectory and its cached path stay live.
                trial_success=copy.copy(suc);trial_spl=copy.copy(spl)
                fork=SimpleNamespace(measurements=Measures([distance,trial_success,trial_spl]),is_stop_called=False)
                stop.step(task=fork)
                trial_success.update_metric(nav_ep,fork);trial_spl.update_metric(nav_ep,fork)
                for k in rules:triggered[k]=dict(t=t,lf=step["action_line"],mode=step["mode"],original_action=step["action"],
                       actual_distance=current,success=float(trial_success.get_metric()),spl=float(trial_spl.get_metric()),
                       prefix_m=float(trial_spl._agent_episode_distance),source_accepts=[q["review_return_lf"] for q in accepted])
            if step["action"]==0:stop.step(task=obs)
            elif step["action"] in (1,2,3):agent.act(step["action"])
            elif step["action"] not in (4,5):raise ValueError("Unknown historical action")
            obs.measurements.update_measures(episode=nav_ep,task=obs)
        actual={k:float(v.get_metric()) for k,v in obs.measurements.measures.items()}
        original=json.loads(meta["metrics_json"])
        ref={k:original[k] for k in actual}
        bound=all(abs(v-ref[k])<(.01 if k=="distance_to_goal" else .0001) for k,v in actual.items())
        return dict(episode=meta["episode_uid"],scene=meta["scene_id"],category=meta["target_category"],
                policy_sha=meta["policy_sha256"],data_sha=dsha,original=ref,replay=actual,bound=bound,
                n=len(stages),legal_steps=legal_steps,legal_entries=passages,logged_available=logged_valid,
                logged_legal_disagreements=logged_disagree,logged_distance_disagreements_gt_1cm=distance_disagree,arms=triggered)
    finally:engine.close()


def run(out):
    sys.path[:0]=[str(ROOT/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,json.loads(HIST.read_text())["paths"])]
    import habitat_sim as hs,probe_action_geometry as geo,probe_habitat_motion as motion
    from replay_full_opportunities import check_start
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
    from habitat.tasks.nav.nav import StopAction,DistanceToGoal,Success,SPL
    from habitat.core.embodied_task import Measurements
    mods=(hs,geo,motion,check_start,HabitatSim,StopAction,DistanceToGoal,Success,SPL,Measurements)
    master=ROOT/"data/episode_master_index.csv";timeline=ROOT/"diagnostics/module_events_02/timeline.jsonl.gz"
    out.mkdir(exist_ok=True,parents=True);(out/"episodes").mkdir(exist_ok=True)
    guard=(out/"worker.lock").open("a");fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    design=dict(code=digest(Path(__file__)),master=digest(master),timeline=digest(timeline),rules=RULES,
        native_files={str(n):digest(Path(inspect.getfile(n))) for n in mods[4:]},
        protocol="All 2,000 original trajectories; replay actual actions with native Habitat pathfinder and original navmesh settings. At each first registered event, before action, submit STOP on a copy of official Success/SPL. If the condition never arises, retain original terminal. All oracle conditions rely on offline truth; the other three use only historical review/write/navigation events. Missing or unbound full terminal excluded from paired counts and shown separately. Intervening only on STOP cannot alter the preceding policy trajectory.")
    spec=out/"design.json"
    if not spec.exists():save(spec,design)
    if json.loads(spec.read_text())!=json.loads(json.dumps(design)):raise ValueError("Changed census")
    with master.open(encoding="utf-8-sig",newline="") as f:meta={z["episode_uid"]:z for z in csv.DictReader(f)}
    counters=defaultdict(Counter);strata=defaultdict(lambda:defaultdict(Counter));seen=set();bound=0
    with gzip.open(timeline,"rt") as f:
        for data in map(json.loads,f):
            uid=data["episode_uid"]
            if uid in seen:raise ValueError("Duplicate original episode")
            seen.add(uid);p=out/"episodes"/(uid.replace(":","_")+".json")
            if not p.exists():
                row=one(meta[uid],data["rows"],mods)
                temp=p.with_suffix(".new");save(temp,row);os.replace(temp,p)
            else:row=json.loads(p.read_text())
            if row["episode"]!=uid:raise ValueError("Stored episode differs")
            if not row["bound"]:continue
            bound+=1
            o=row["original"]
            for k in RULES:
                got=row["arms"].get(k);end=got if got is not None else o
                vals={f'{int(o["success"])}->{int(end["success"])}':1,"trigger":int(got is not None),"n":1,
                      "delta_spl":end["spl"]-o["spl"],"saved_actions":row["n"]-1-got["t"] if got else 0}
                counters[k].update(vals)
                for axis,value in (("scene",row["scene"]),("category",row["category"])):
                    strata[axis+"/"+value][k].update(vals)
    if seen!=set(meta) or len(seen)!=2000:raise ValueError("Wrong population")
    save(out/"strata.json",dict(strata))
    save(out/"summary.json",dict(registered=len(seen),bound=bound,unbound=len(seen)-bound,counts=counters))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    run(p.parse_args().out)
