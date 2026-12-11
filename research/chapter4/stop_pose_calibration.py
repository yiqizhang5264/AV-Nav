"""Collect matched views around held-out physical target instances to study observation and stopping separately."""
import argparse
from collections import Counter,defaultdict
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from near_view_forks import common
from replay_handoff_landmarks import mask_outcome
from source_pair import digest,save


ROUTES={"reference":[],"yaw_left":[2,2],"yaw_right":[3,3],"approach":[1],
        "back025":[3]*6+[1]+[2]*6,"back075":[3]*6+[1]*3+[2]*6,
        "back150":[3]*6+[1]*6+[2]*6,"side050":[2]*3+[1]*2+[3]*3,"episode_start":[]}


def hashkey(x):
    return hashlib.sha256(("ch4-stop-station/20261212/"+str(x)).encode()).hexdigest()


def register(runs):
    plan=[];seen=set()
    for fold,suffix in [("train","f288"),("dev","g60")]:
        panel=runs/("ch4_source_views_20261211_"+suffix)/"protocol.json"
        groups=defaultdict(list)
        for q in json.loads(panel.read_text())["samples"]:groups[q["scene"]].append(q)
        c=Counter()
        for scene,rows in sorted(groups.items(),key=lambda x:hashkey(x[0])):
            if scene in seen:raise ValueError("Training and development scenes overlap")
            seen.add(scene)
            row=min(rows,key=lambda r:(c[r["category"]],hashkey(r["row_sha256"])))
            c[row["category"]]+=1
            with gzip.open(row["source"],"rt") as f:data=json.load(f)
            ep=data["episodes"][row["row_index"]]
            key=Path(ep["scene_id"]).name+"_"+ep["object_category"]
            goals=[g for g in data["goals_by_category"][key] if g["view_points"]]
            g=min(goals,key=lambda g:hashkey(row["row_sha256"]+"/"+str(g["object_id"])))
            vi=min(range(len(g["view_points"])),key=lambda i:hashkey(row["row_sha256"]+"/"+str(g["object_id"])+"/"+str(i)))
            plan.append(dict(fold=fold,scene=scene,row=row,instance=g["object_id"],view_index=vi,source_panel=digest(panel)))
    return plan


def acquire(case,asset,modules,out,gpu):
    lib,detector,native=modules;v,h=lib.v,lib.h;row=case["row"]
    with gzip.open(row["source"],"rt") as f:data=json.load(f)
    ep=data["episodes"][row["row_index"]];key=Path(ep["scene_id"]).name+"_"+ep["object_category"]
    goals=[g for g in data["goals_by_category"][key] if g["view_points"]]
    goal,=[g for g in goals if g["object_id"]==case["instance"]]
    anchor=goal["view_points"][case["view_index"]]["agent_state"]
    sim=v.build_sim(asset,gpu,policy_mesh=True)
    try:
        agent=sim.get_agent(0);table=v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
        mapping=v.sem.goal_mapping(sim.semantic_scene,table,goals,row["category"])
        legal=[g["semantic_id"] for g in mapping["goals"] if not g["reasons"]]
        targets=np.asarray([a["agent_state"]["position"] for g in goals for a in g["view_points"]],np.float32)
        dist=h.geo.distance_query(v.hs,sim.pathfinder,targets)
        initial_geo=dist(np.asarray(ep["start_position"],dtype=np.float32))
        from_start=h.geo.distance_query(v.hs,sim.pathfinder,np.asarray([ep["start_position"]],np.float32))
        reachable=from_start(np.asarray(anchor["position"],dtype=np.float32))
        base=dict(uid=row["uid"],fold=case["fold"],scene=row["scene"],row_index=row["row_index"],
                  category=row["category"],goal=row["category"],instance=case["instance"],anchor=anchor,
                  legal_ids=legal,complete=mapping["aligned"],initial_geodesic=initial_geo,
                  reference_to_start=reachable,registered_initial=row["initial_geodesic"],views={})
        if initial_geo is None or abs(initial_geo-row["initial_geodesic"])>.10:
            return dict(base,status="unbound_original_start")
        if reachable is None or not np.isfinite(reachable):return dict(base,status="unreachable_reference")
        if not sim.pathfinder.is_navigable(np.array(anchor["position"],np.float32)):
            return dict(base,status="reference_off_mesh")
        folder=out/(row["scene"]+"_"+str(row["row_index"]));folder.mkdir(exist_ok=True)
        for arm,commands in ROUTES.items():
            start=ep if arm=="episode_start" else dict(start_position=anchor["position"],start_rotation=anchor["rotation"])
            v.set_start(agent,start);collisions=0;length=0.
            for cmd in commands:
                before=agent.get_state().position.copy()
                collisions+=int(agent.act(cmd));length+=float(np.linalg.norm(agent.get_state().position-before))
            st=agent.get_state();raw=sim.get_sensor_observations();rgb=v.rgb_only(raw)
            legal_distance=dist(st.position)
            enc,boxes=detector.target_boxes(rgb,row["category"])
            obs=dict(world=st.position.tolist(),rotation=v.sem.q_wxyz(st.sensor_states["rgb"].rotation),
                     rgb_sha=v.sha(rgb.tobytes()),depth_sha=v.sha(raw["depth"].tobytes()),commands=commands,
                     path_m=length,collision=collisions,achieved=abs(length-.25*commands.count(1))<=.04,
                     legal_distance=legal_distance,stop_legal=legal_distance is not None and legal_distance<.10,
                     proposed_boxes=len(boxes),target_pixels={str(i):int((raw["sem"]==i).sum()) for i in legal},top=None)
            if boxes:
                mask=detector.mask(enc,boxes[0],rgb.shape[:2]).astype(np.uint8)
                info=mask_outcome(dict(depth=raw["depth"],semantic=raw["sem"]),mask,legal,table,native,row["category"],True)
                metric=raw["depth"][mask!=0];valid=metric[(metric>.5)&(metric<5.)&np.isfinite(metric)]
                obs["top"]=dict(**boxes[0],mask_sha=v.sha(mask.tobytes()),valid_pixels=len(valid),
                        metric_quantiles=np.quantile(valid,[.1,.5,.9]).tolist() if len(valid) else None,**info)
                if not cv2.imwrite(str(folder/(arm+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):raise IOError(arm)
                np.savez_compressed(folder/(arm+".npz"),predicted_mask=mask,depth=raw["depth"])
            base["views"][arm]=obs
        return dict(base,status="bound" if base["views"]["reference"]["stop_legal"] else "reference_fails_protocol")
    finally:sim.close()


def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    lock=(a.out/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    p=a.out/"design.json"
    if not p.exists():
        save(p,dict(code=digest(Path(__file__)),rows=register(a.runs),commands=ROUTES,assets=digest(a.manifest),
             design="One hash-ordered row per existing training/development scene, balancing categories within each fold. One hash-ordered official instance and one hash-ordered official view per row. Test the same reference at different yaws, and real movements of preset lengths at restored yaw, plus the original episode start. No detector, review, image or model output used in enrollment.",
             scope="A target-centered diagnostic sample, privileged only for offline camera placement and labels. It estimates discrimination of geometry/visual identity when position and yaw vary, not unbiased natural navigation performance. Blocked movements retained. No online policy has access to target positions. Excludes all independent final scenes."))
    design=json.loads(p.read_text())
    if design["code"]!=digest(Path(__file__)) or design["commands"]!=ROUTES or design["assets"]!=digest(a.manifest):raise ValueError("Frozen experiment changed")
    assets={r["scene"]:r for r in json.loads(a.manifest.read_text())["inventory"]}
    modules=common(a)
    for i,c in enumerate(design["rows"]):
        path=a.out/f'{i:03d}_{c["scene"]}.json'
        if path.exists():continue
        while True:
            if a.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:time.sleep(5);continue
            with a.lock.open("a") as g:
                fcntl.flock(g,fcntl.LOCK_EX)
                if a.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                z=acquire(c,assets[c["scene"]],modules,a.out,a.gpu)
            break
        save(path,z);print(c["scene"],z["status"],flush=True)
    save(a.out/"complete.json",dict(n=len(design["rows"]),design=digest(p)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("runs","manifest","library","lock","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
