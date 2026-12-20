"""Post-hoc, action-locked replay of a named live evaluation. No online policy changes."""
import argparse
import collections
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=1, allow_nan=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("research", type=Path)
    ap.add_argument("batch", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("indices", nargs="+")
    ap.add_argument("--anchor", type=int)
    args = ap.parse_args()
    root = args.research
    src = root / "checkout/beliefmapnav_failure_research/scripts"
    runtime = read(root / "experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:] = [str(src), *filter(None, runtime["paths"])]
    import cv2
    import habitat_sim as hs
    import numpy as np
    import yaml
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start, run_config
    from restore_native_sensor_snapshot import apply

    args.out.mkdir(exist_ok=False)
    master = {x["episode_uid"]: x for x in geo.read_csv(root/"data/episode_master_index.csv")}
    inputs = {}
    for key in args.indices:
        p = args.batch/"episodes"/key/"attempt_01/run"
        inputs[read(p/"outcome.json")["identity"]] = p
    with gzip.open(root/"diagnostics/module_events_02/timeline.jsonl.gz", "rt") as f:
        orig = {r["episode_uid"]: [s["action"] for s in r["rows"]]
                for r in map(json.loads, f) if r["episode_uid"] in inputs}
    save(args.out/"manifest.json", dict(cmd=sys.argv, python=sys.executable,
         commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), habitat=hs.__version__,
         mode="offline simulator replay and path-only counterfactuals",
         hashes={str(src/f):geo.checksum(src/f) for f in ["replay_full_opportunities.py",
         "probe_action_geometry.py","probe_habitat_motion.py","probe_semantic_windows.py","restore_native_sensor_snapshot.py"]}))

    for uid,p in inputs.items():
        row = master[uid]
        dest = args.out/uid.replace(":", "_")
        dest.mkdir()
        run, flat, _ = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
        ep, mesh, key, groups, ds = geo.episode_geometry(row, run)
        assert ds == read(p/"identity.json")["shard_sha256"]
        goals = [g for g in geo.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][key] if g["view_points"]]
        cfg,_ = motion.create_config(hs,row,ep,mesh,run,flat)
        specs,_,tilt = sem.camera_and_actions(hs,flat)
        cfg.agents[0].sensor_specifications = specs
        cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
        cfg.sim_cfg.gpu_device_id = 0
        sim = hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        try:
            table = sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh",".semantic.txt")))
            mapping = sem.goal_mapping(sim.semantic_scene,table,goals,row["target_category"])
            assert mapping["aligned"],mapping
            ids = [g["semantic_id"] for g in mapping["goals"]]
            views = np.vstack([g[2] for g in groups])
            dist = geo.distance_query(hs,sim.pathfinder,views)
            agent = sim.get_agent(0)
            events = rows(p/"active/events.jsonl")
            trace = rows(p/"prefix.jsonl")
            obs = {a["t"]:a for a in events if a["event"]=="obs"}
            out = read(p/"outcome.json")
            assert [a["action"] for a in trace] == out["actions"]
            meas = yaml.safe_load((p/"hydra/.hydra/config.yaml").read_text())["habitat"]["task"]["measurements"]
            assert meas["distance_to_goal"]["distance_to"] == "VIEW_POINTS"
            radius = float(meas["success"]["success_distance"])
            save(dest/"input.json",dict(uid=uid, mapping=mapping, source=str(p), measurements=meas,
                source_commit=read(p/"launch.json")["commit"], dataset_sha256=ds, actions_sha256=out["action_sha256"],
                mesh=str(mesh), metrics=out["metrics"], conditions=run, history_sha=hashlib.sha256(bytes(orig[uid])).hexdigest()))
            selected = {a["t"] for a in events if a["event"] in ("trigger","native_bound","exposure","return_to_native")}
            selected.update(range(max(0,len(trace)-10),len(trace)))
            selected.update(t for t in obs if obs[t]['boxes'])
            def hist(labels):
                k,n = np.unique(labels,return_counts=True)
                return [[int(k[i]),table.get(int(k[i]),{}).get("category"),int(n[i])] for i in np.argsort(-n)[:6]]
            if args.anchor is not None:
                anchor=args.anchor
                assert max(check_start(sim,ep))<1e-5
                for action in out["actions"][:anchor]:
                    apply(agent,action,tilt)
                def capture():
                    ss=sim.get_sensor_observations()
                    rgb=ss["rgb"][:,:,:3].copy()
                    lab=ss["semantic"].reshape(rgb.shape[:2])
                    hit={k:int(np.count_nonzero(lab==k)) for k in ids}
                    return rgb,{k:v for k,v in hit.items() if v},lab
                base=agent.get_state()
                def reset():
                    assert max(check_start(sim,ep))<1e-5
                    for a in out["actions"][:anchor]:
                        apply(agent,a,tilt)
                rgb0,_,_=capture()
                def verify():
                    rgb=capture()[0]
                    assert hashlib.sha256(str((rgb.dtype.str,rgb[None].shape)).encode()+rgb.tobytes()).hexdigest()==trace[anchor]["pre"]["rgb"]
                verify()
                cv2.imwrite(str(dest/"before.png"),rgb0[:,:,::-1])
                def turn(j):
                    return [2]*j if j<=6 else [3]*(12-j)
                def scan(seq,label):
                    best=-1
                    probes=[]
                    for j in range(12):
                        for tiltset in [[],[5],[4]]:
                            reset()
                            for cmd in seq+turn(j)+tiltset:apply(agent,cmd,tilt)
                            rgb,hit,semim=capture()
                            total=sum(hit.values())
                            probes.append(dict(cmds=seq+turn(j)+tiltset,hit=hit,n=total,d=dist(agent.get_state().position)))
                            if total>best:
                                best=total
                                cv2.imwrite(str(dest/(label+".png")),rgb[:,:,::-1])
                                np.savez_compressed(dest/(label+".npz"),labels=semim)
                    return probes
                start=scan([],"start")
                reset()
                verify()
                cand=[]
                for j in range(12):
                    reset()
                    for cmd in turn(j):apply(agent,cmd,tilt)
                    path=[]
                    for steps in range(1,7):
                        apply(agent,1,tilt)
                        pos=agent.get_state().position
                        path.append([pos.tolist(),dist(pos)])
                        cand.append(dict(cmds=turn(j)+[1]*steps,d=path[-1][1],path=list(path)))
                best=min(cand,key=lambda k:k["d"])
                test=scan(best["cmds"],"near")
                candidates=[]
                for _,sid,vs in groups:
                    k=int(np.linalg.norm(vs-base.position,axis=1).argmin())
                    candidates.append(dict(id=sid,at=vs[k].tolist(),distance=geo.distance_query(hs,sim.pathfinder,vs)(base.position),
                      heights=collections.Counter(round(float(v[1]),1) for v in vs)))
                reference=[]
                for goal in goals:
                    sid=int(goal["object_id"])
                    views=goal["view_points"]
                    nearest=min(views,key=lambda v:np.linalg.norm(np.asarray(v["agent_state"]["position"])-base.position))
                    largest=max(views,key=lambda v:v["iou"])
                    for model,v in [("nearest",nearest),("largest",largest)]:
                        pose=v["agent_state"]
                        check_start(sim,dict(start_position=pose["position"],start_rotation=pose["rotation"]))
                        pos=agent.get_state().position
                        testpoints=[]
                        for adjust in [[],[4],[5]]:
                            check_start(sim,dict(start_position=pose["position"],start_rotation=pose["rotation"]))
                            for k in adjust:apply(agent,k,tilt)
                            rgb,hits,lab=capture()
                            testpoints.append(dict(tilt=adjust,hits=hits))
                            if not adjust:
                                cv2.imwrite(str(dest/f"ref_{sid}_{model}.png"),rgb[:,:,::-1])
                        path=hs.ShortestPath()
                        path.requested_start=base.position
                        path.requested_end=pos
                        ok=sim.pathfinder.find_path(path)
                        reference.append(dict(id=sid,selection=model,pose=v,checks=testpoints,
                                              route_length=float(path.geodesic_distance) if ok else None,
                                              path=[np.asarray(x).tolist() for x in path.points] if ok else None))
                save(dest/"scans.json",dict(anchor=anchor,start=start,best=best,near=test,options=cand,goals=candidates,reference=reference))
                print(anchor,best,max(v["n"]for v in start),max(v["n"]for v in test),flush=True)
                continue
            for tag,cmds in [("live",out["actions"]),("historical",orig[uid])]:
                assert max(check_start(sim,ep))<1e-5
                data = []
                for t,a in enumerate(cmds):
                    state=agent.get_state()
                    xyz=state.position
                    d=dist(xyz)
                    sensors=sim.get_sensor_observations()
                    rgb=sensors["rgb"][:,:,:3].copy()
                    label=sensors["semantic"].reshape(rgb.shape[:2])
                    digest=hashlib.sha256(str((rgb.dtype.str,rgb[None].shape)).encode()+rgb.tobytes()).hexdigest()
                    if tag=="live":
                        assert digest==trace[t]["pre"]["rgb"],(uid,t,digest,trace[t]["pre"]["rgb"])
                    totals=np.bincount(label[(label>=0)&(label<=max(ids))].astype(np.int64),minlength=max(ids)+1)
                    pix={str(k):int(totals[k]) for k in ids}
                    pix={k:n for k,n in pix.items() if n}
                    rec=dict(t=t,act=a,xyz=xyz.tolist(),d=d,goal_px=pix,rgb=digest,any_labels=int(np.count_nonzero(label>0)))
                    if tag=="live":
                        rec["box_stats"]=[]
                        for box,score in obs[t]["boxes"]:
                            x,y,r,b=[int(round(k)) for k in box]
                            sub=label[y:b,x:r]
                            rec["box_stats"].append(dict(xyxy=[x,y,r,b],score=score,
                                  hits=int(np.isin(sub,ids).sum()),top=hist(sub)))
                        if t in selected or (pix and not any(v["goal_px"] for v in data)):
                            cv2.imwrite(str(dest/f"t{t}.png"),rgb[:,:,::-1])
                            np.savez_compressed(dest/f"t{t}.npz",labels=label)
                    if a:
                        apply(agent,a,tilt)
                    rec["move"]=float(np.linalg.norm(agent.get_state().position-xyz))
                    data.append(rec)
                end=dist(agent.get_state().position)
                if tag=="live":
                    assert abs(end-out["metrics"]["metrics"]["distance_to_goal"])<1e-4,(uid,end)
                save(dest/f"{tag}.json",dict(rows=data,last_distance=end))
                print(uid,tag,len(data),end,min(r["d"] for r in data),sum(bool(r["goal_px"]) for r in data),flush=True)
                if tag=="live" and cmds[-1]==0:
                    # Branch from actual pre-STOP position with the same action space and navigation mesh.
                    original=agent.get_state()
                    branches=[]
                    for length in range(1,5):
                        for seq in itertools.product([1,2,3],repeat=length):
                            if seq[-1]!=1: continue
                            assert max(check_start(sim,ep))<1e-5
                            for a in cmds[:-1]:
                                apply(agent,a,tilt)
                            assert np.linalg.norm(agent.get_state().position-original.position)<1e-5
                            path=[]
                            for k in seq:
                                apply(agent,k,tilt)
                                pos=agent.get_state().position
                                path.append(dict(xyz=pos.tolist(),d=dist(pos)))
                            branches.append(dict(actions=list(seq)+[0],path=path,
                                            would_meet_distance=path[-1]["d"]<radius))
                    save(dest/"motion_branches.json",branches)
        finally:
            sim.close()


if __name__=="__main__":
    main()

