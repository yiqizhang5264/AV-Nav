"""Resolve which official goal viewpoints had actually been reached at each natural STOP."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import time

import numpy as np
from bind_continuation_views import read,lines,tensor_sha
from near_view_forks import common
from source_pair import digest,save


def run(a):
    import yaml
    a.out.mkdir(parents=True,exist_ok=True)
    g=(a.out/"worker.lock").open("a");fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=read(a.study/"plan.json")
    src,=[r for r in read(a.source/"protocol.json")["samples"] if r["uid"]==plan["uid"]]
    asset,=[r for r in read(a.manifest)["inventory"] if r["scene"]==src["scene"]]
    if digest(Path(src["source"]))!=src["source_sha256"]:raise ValueError("Changed source")
    with gzip.open(src["source"],"rt") as f:ds=json.load(f)
    ep=ds["episodes"][src["row_index"]]
    targets=[q for q in ds["goals_by_category"][Path(ep["scene_id"]).name+"_"+src["category"]] if q.get("view_points")]
    prereg=dict(source=digest(a.source/"protocol.json"),plan=digest(a.study/"plan.json"),bound=digest(a.bound/"protocol.json"),
        rule="Replay the actual returned actions; require bit-identical RGB at all registered landmarks and final STOP, and minimum per-instance geodesic agreeing with official distance. Determine every legal instance within the actual task success radius, and per-instance distances at all bound camera landmarks. Oracle attribution only.",
        code=digest(Path(__file__)))
    if not (a.out/"design.json").exists():save(a.out/"design.json",prereg)
    if read(a.out/"design.json")!=prereg:raise ValueError("Terminal analysis design changed")
    lib,_,_=common(a);v,h=lib.v,lib.h
    for arm in plan["schedule"]:
        dest=a.out/(arm+".json")
        if dest.exists():continue
        path=a.bound/(arm+".json")
        while not path.exists():time.sleep(5)
        case=read(path)
        worker=Path(case["native"]["record"])
        seq=lines(worker/"prefix.jsonl")
        cfg=yaml.safe_load((worker/"hydra/.hydra/config.yaml").read_text())["habitat"]["task"]
        tilt={4:cfg["actions"]["look_up"]["tilt_angle"],5:-cfg["actions"]["look_down"]["tilt_angle"]}
        thresh=cfg["measurements"]["success"]["success_distance"]
        real=read(worker/"outcome.json")["metrics"]["metrics"]
        while True:
            if a.renderer_lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:
                time.sleep(5);continue
            with a.renderer_lock.open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if a.renderer_lock.with_suffix(".priority").exists() or v.free_gpu_mib(a.gpu)<6144:continue
                sim=v.build_sim(asset,a.gpu,policy_mesh=True)
                try:
                    table=v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
                    mapping=v.sem.goal_mapping(sim.semantic_scene,table,targets,src["category"])
                    if not mapping["aligned"]:raise ValueError("Incomplete official instance mapping")
                    estimates={str(q["object_id"]):h.geo.distance_query(v.hs,sim.pathfinder,np.array(
                        [p["agent_state"]["position"] for p in q["view_points"]],np.float32)) for q in targets}
                    agent=sim.get_agent(0);v.set_start(agent,ep);points={}
                    for t,state in enumerate(seq):
                        if str(t) in case["paired"]:
                            rgb=v.rgb_only(sim.get_sensor_observations())
                            if tensor_sha(rgb[None,...])!=state["pre"]["rgb"]:raise ValueError("Unbound native camera")
                            pos=agent.get_state().position
                            dd={sid:measure(pos) for sid,measure in estimates.items()}
                            points[str(t)]=dict(position=pos.tolist(),distances=dd,legal=[sid for sid,d in dd.items() if d is not None and d<thresh])
                        h.actuate(agent,state["action"],tilt)
                    pos=agent.get_state().position
                    final={sid:measure(pos) for sid,measure in estimates.items()}
                finally:sim.close()
            break
        near=min(d for d in final.values() if d is not None)
        winners=[n for n,d in final.items() if d is not None and d<thresh]
        ok=abs(near-real["distance_to_goal"])<.01 and bool(winners and seq[-1]["action"]==0)==bool(real["success"])
        save(dest,dict(uid=src["uid"],arm=arm,source_sha=digest(path),official=real["distance_to_goal"],last_action=seq[-1]["action"],
            threshold=thresh,terminal_distance=near,registration_ok=ok,legal_instances=winners,final_distances=final,landmarks=points))
        print(arm,ok,winners,flush=True)
    save(a.out/"complete.json",dict(n=len(plan["schedule"])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("study","source","manifest","library","renderer_lock","bound","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
