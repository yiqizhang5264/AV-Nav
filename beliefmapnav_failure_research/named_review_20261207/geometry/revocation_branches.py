"""Test a fixed candidate-following control and bounded real-action Oracle at recorded revocations."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import habitat_sim as hs
import numpy as np
import terminal_branches as branch
import audit_terminal_goal_geometry as terminal_geo
import probe_action_geometry as geo
import replay_full_opportunities as replay
from replay_invalidation_stop import trigger
from verify_full_opportunities import load_unique, sha256


def aim_controller(engine, aim, budget):
    """Fixed planar point servo using only the former online waypoint, native 30deg turns and odometry."""
    agent=engine.get_agent(0)
    out=[]
    while len(out)<budget:
        s=agent.get_state()
        v=aim-s.position[[0,2]]
        if np.linalg.norm(v)<=.6:
            break
        yaw=2*math.atan2(s.rotation.y,s.rotation.w)
        target_yaw=math.atan2(-float(v[0]),-float(v[1]))
        diff=(target_yaw-yaw+math.pi)%(2*math.pi)-math.pi
        action=1 if abs(diff)<=math.pi/12+1e-6 else (2 if diff>0 else 3)
        if action==1 and out.count(1)>=4:
            break
        agent.act(action)
        out.append(action)
    return out


def native_setup(index, old, engines, actions):
    start_cfg, flat, src=replay.run_config(Path(index["provenance_path"]).with_name("stderr.log"))
    ep, mesh, key, groups, dataset_sha=geo.episode_geometry(index,start_cfg)
    if (src["extracted_block_sha256"]!=old["config_sha256"] or old["dataset_sha256"]!=dataset_sha or
            old["actions_sha256"]!=hashlib.sha256(bytes(actions)).hexdigest()):
        raise ValueError("Archived geometry/config/actions changed")
    eng=engines.get(index,ep,mesh,start_cfg,flat,old["config_sha256"])
    if max(replay.check_start(eng,ep))>1e-5:
        raise ValueError("Incorrect episode origin")
    return eng,ep,np.concatenate([g[2] for g in groups]).astype(np.float32),groups


def revocation(index,native,item,record,engines):
    u=index["episode_uid"]; rows=item["rows"]
    actions=[r["action"] for r in rows]
    t=record["step"]; prev=rows[t-1]
    if not trigger(rows[t]) or any(trigger(r) for r in rows[:t]) or prev["mode"]!="navigate":
        raise ValueError("Registration is not first original near counter/invalidation")
    vals={}
    for name in ("origin_theta_rad","goal_xy_m"):
        events=[x for x in prev["events"] if x["event"]==name]
        if len(events)!=1:
            raise ValueError((u,t,name,events))
        vals[name]=events[0]
    eng,ep,views,groups=native_setup(index,native,engines,actions)
    poses,trace=replay.measure_motion(hs,eng,actions[:t-1],views)
    s=eng.get_agent(0).get_state()
    aim=terminal_geo.implied_aim_xz(s.position,2*math.atan2(s.rotation.y,s.rotation.w),
                                    vals["goal_xy_m"]["value"],vals["origin_theta_rad"]["value"])
    if actions[t-1] in (1,2,3):
        eng.get_agent(0).act(actions[t-1])
    root=eng.get_agent(0).get_state()
    rad=native["radius_m"]
    measure=branch.geodesic(eng,views)
    d0=measure(root.position)
    if abs(d0-record["pre_stop_distance_m"])>=1e-4 or list(trace)!=native["cached_distance_trace_m"][:t]:
        raise ValueError(f"{u}: branch root is inconsistent with archive")
    limit=min(7,native["max_episode_steps"]-t-1)
    moves,search=branch.bounded_search(eng,views,limit,rad)
    eng.get_agent(0).set_state(root,reset_sensors=False)
    blind=aim_controller(eng,aim,limit)
    prefix=actions[:t]
    pref_hash=hashlib.sha256(bytes(prefix)).hexdigest()
    runs={}
    for name,seq in [("former_aim_servo",blind),("immediate_stop",[]),("bounded_oracle",moves or [])]:
        runs[name]=branch.branch_run(eng,ep,prefix+seq+[0],views,native["cached_distance_trace_m"][:t+1],t,pref_hash,rad)
    if (runs["immediate_stop"]["success"]!=record["stop"]["success"] or
           runs["bounded_oracle"]["success"]!=int(moves is not None)):
        raise ValueError("Native replay did not validate a branch")
    return dict(uid=u,t=t,original=record["original"],selected_old_aim_xz=aim.tolist(),
                former_aim_stdout_lf={k:v["lf"] for k,v in vals.items()},initial_distance_m=d0,
                pre_legal=d0<rad,search=search,oracle_found=moves is not None,
                controls=runs,source_stdout_lf=rows[t]["action_line"])


def longer_terminal(row,native,engines,actions):
    eng,ep,views,groups=native_setup(row,native,engines,actions)
    prefix=actions[:-1]
    poses,trace=replay.measure_motion(hs,eng,prefix,views)
    if not np.allclose(trace,native["cached_distance_trace_m"][:-1],atol=1e-5,rtol=0):
        raise ValueError("Terminal prefix drift")
    agent=eng.get_agent(0); root=agent.get_state()
    radius=native["radius_m"]
    measure=branch.geodesic(eng,views)
    remaining=native["max_episode_steps"]-len(prefix)-1
    if remaining<0:
        raise ValueError("Negative action budget")
    results=[]; by_view=[]; stop=None
    # Extend the local action depth for a nearly eligible body position.
    if trace[-1]<1.1:
        stop,info=branch.bounded_search(eng,views,min(12,remaining),radius)
        results.append(dict(method="bounded_12_actions_four_translations",found=stop is not None,search=info))
    if stop is None:
        for i,x in enumerate(views):
            p=hs.ShortestPath(); p.requested_start=root.position; p.requested_end=x
            if eng.pathfinder.find_path(p) and math.isfinite(p.geodesic_distance):
                by_view.append((float(p.geodesic_distance),i))
        attempts=[]
        for dist,i in sorted(by_view)[:16]:
            agent.set_state(root,reset_sensors=False)
            fol=hs.nav.GreedyGeodesicFollower(eng.pathfinder,agent,goal_radius=radius*.95)
            seq=[]; best=trace[-1]
            while len(seq)<min(96,remaining):
                try:
                    act=fol.next_action_along(views[i])
                except hs.errors.GreedyFollowerError:
                    break
                if act not in (1,2,3):
                    break
                agent.act(act); seq.append(act)
                d=measure(agent.get_state().position); best=min(d,best)
                if d<radius:
                    stop=seq
                    break
            attempts.append(dict(endpoint=i,initial_geodesic_m=dist,steps=len(seq),min_to_any_view_m=best))
            if stop is not None:
                break
        results.append(dict(method="greedy_geodesic_follower_top16_views_up_to96_actions",found=stop is not None,attempts=attempts))
    final=branch.branch_run(eng,ep,prefix+(stop or [])+[0],views,native["cached_distance_trace_m"][:-1],
                       len(prefix),hashlib.sha256(bytes(prefix)).hexdigest(),radius)
    if bool(final["success"])!=(stop is not None):
        raise ValueError("Longer path could not be validated from the true episode start")
    return dict(uid=row["episode_uid"],original_t=len(prefix),initial_m=trace[-1],initial_xyz=poses[-1].tolist(),
                   original_remaining_motion_steps=remaining,trials=results,result=final)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("study","selection","terminal_run","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("CPU geometry only")
    a.out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    idx=load_unique(a.study/"data/episode_master_index.csv")
    native=load_unique(a.study/"diagnostics/full_opportunities_01/episodes.jsonl")
    selected={r["uid"] for r in json.loads(a.selection.read_text())}
    trigger_file=a.study/"diagnostics/invalidation_stop_01/triggers.json"
    registered={r["episode_uid"]:r for r in json.loads(trigger_file.read_text())}
    terminals={r["uid"] for r in (json.loads(l) for l in (a.terminal_run/"episodes.jsonl").read_text().splitlines())
                   if r["group"]=="bad_stop_true_positive" and not r["oracle_found"]}
    events={}
    timeline=a.study/"diagnostics/module_events_02/timeline.jsonl.gz"
    with gzip.open(timeline,"rt") as f:
        for line in f:
            r=json.loads(line); u=r["episode_uid"]
            if u in registered or u in terminals:
                events[u]=r
    engines=replay.EngineCache(hs)
    all_rows=[]; longs=[]
    try:
        for u in sorted(terminals):
            long=longer_terminal(idx[u],native[u],engines,[r["action"] for r in events[u]["rows"]])
            longs.append(long)
        (a.out/"extended_terminal.json").write_text(json.dumps(longs,indent=2,allow_nan=False)+"\n")
        with (a.out/"revocations.jsonl").open("x") as f:
            for u in sorted(registered):
                v=revocation(idx[u],native[u],events[u],registered[u],engines)
                v["named"]=u in selected
                all_rows.append(v)
                f.write(json.dumps(v,allow_nan=False)+"\n");f.flush()
    finally:
        engines.close()
    metrics={}
    for key,rr in [("named", [r for r in all_rows if r["named"]]),("all_registered",all_rows)]:
        m={}
        for method in ("immediate_stop","former_aim_servo","bounded_oracle","bounded_oracle_or_continue"):
            contrasts={}
            for original in (0,1):
                batch=[r for r in rr if r["original"]["success"]==original]
                arms=[(r["controls"]["bounded_oracle"] if r["oracle_found"] else r["original"])
                        if method=="bounded_oracle_or_continue" else r["controls"][method] for r in batch]
                contrasts[str(original)]=dict(n=len(batch),success=sum(a["success"] for a in arms),
                        total_delta_steps=sum(a["steps"]-r["original"]["steps"] for r,a in zip(batch,arms)),
                        total_delta_path_m=sum(a["path_m"]-r["original"]["path_m"] for r,a in zip(batch,arms)),
                        total_delta_spl=sum(a["spl"]-r["original"]["spl"] for r,a in zip(batch,arms)))
            m[method]=contrasts
        metrics[key]=m
    report=dict(groups=metrics,elapsed_s=time.monotonic()-start,python=sys.executable,habitat=hs.__version__,
          hashes={str(p):sha256(p) for p in (Path(__file__),Path(branch.__file__),a.out/"revocations.jsonl",a.out/"extended_terminal.json",timeline)})
    (a.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(metrics))


if __name__=="__main__":
    main()
