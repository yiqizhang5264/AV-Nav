"""Run native fixed-point approach after matched camera branches using their actual verified observations."""
import argparse
from collections import Counter,defaultdict
import csv
import fcntl
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
from conditional_near_navigation import native_conditions
from near_view_forks import common
from source_pair import POLICY,ROOT,digest,save


def bindings(gpu):
    import torch
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff,quaternion_rotate_vector
    from replay_blacklist_pointnav import PINNED,WEIGHT,original_method
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    for f,expected in PINNED.items():
        if digest(POLICY/f)!=expected:raise ValueError("Different native PointNav source")
    torch.cuda.set_device(gpu)
    return SimpleNamespace(torch=torch,Depth=HabitatSimDepthSensor,Heading=HeadingSensor,
            quaternion=quaternion_from_coeff,rotate=quaternion_rotate_vector,weight=WEIGHT,
            act=original_method(POLICY,torch,np),Wrapper=WrappedPointNavResNetPolicy,near=native_conditions())


def eligible(branch,score):
    if branch["ordinary_stopped"]:return "original_earlier_stop"
    if not branch["achieved"]:return "unreached"
    if branch["pitch"]:return "nonlevel_endpoint"
    if not score["accepted"]:return "no_positive_native_review"
    det=branch["detections"][0]
    if not det["trials"] or not det["trials"][0]["native"].get("goal"):return "no_projected_goal"
    return "test"


def episode(case,meta,seq,reviews,lib,tools,gpu):
    h,v=lib.h,lib.v
    flat,_=h.geo.extract_config(Path(meta["provenance_path"]).with_name("stderr.log"))
    pp="habitat_baselines.rl.policy."
    weights=POLICY/flat[pp+"pointnav_policy_path"]
    if digest(weights)!=tools.weight:raise ValueError("Different PointNav weights")
    ds=flat["habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.min_depth"]
    de=flat["habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.max_depth"]
    norm=flat["habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.normalize_depth"]
    d_cfg=SimpleNamespace(uuid="depth",min_depth_value=ds,max_depth_value=de,normalize_depth=norm)
    success_limit=flat["habitat.task.measurements.success.success_distance"]
    torch=tools.torch
    wrapper=tools.Wrapper(str(weights),device="cuda")
    buffers={k:x.clone() for k,x in wrapper.policy.named_buffers()}
    if any(isinstance(x,torch.nn.Dropout) and x.training and x.p for x in wrapper.policy.modules()):
        raise ValueError("Active dropout")
    sim,ep,groups,_,tilt,_,_=lib.setup(meta,gpu)
    try:
        agent=sim.get_agent(0);start=tools.quaternion(ep["start_rotation"])
        def pose():
            st=agent.get_state()
            local=tools.rotate(start.inverse(),st.position-np.asarray(ep["start_position"],dtype=np.float32))
            return (np.array([-local[2],-local[0]],dtype=np.float32),
                    float(tools.Heading._quat_to_xy_heading(None,st.rotation.inverse()*start)[0]))
        output={}
        for arm,b in case["branches"].items():
            selection=eligible(b,reviews["measured"][arm])
            header=dict(selection=selection,observation_actions=len(b["attempted"]),observation_path=b["path_m"])
            if selection not in ("test","original_earlier_stop"):
                output[arm]=header;continue
            v.set_start(agent,ep)
            dist=h.geo.distance_query(v.hs,sim.pathfinder,np.concatenate([g[2] for g in groups]))
            shortest=dist(agent.get_state().position);prefix=0.
            for cmd in seq[:case["source_t"]]:
                before=agent.get_state().position.copy();h.actuate(agent,cmd,tilt)
                prefix+=float(np.linalg.norm(before-agent.get_state().position))
            for cmd in b["attempted"]:h.actuate(agent,cmd,tilt)
            obs=sim.get_sensor_observations()
            if v.sha(v.rgb_only(obs).tobytes())!=b["rgb_sha256"] or v.sha(obs["depth"].tobytes())!=b["depth_sha256"]:
                raise ValueError("Registered camera endpoint changed")
            if np.linalg.norm(agent.get_state().position-b["xyz"])>1e-5:raise ValueError("Body pose changed")
            if selection=="original_earlier_stop":
                d=dist(agent.get_state().position);ok=d is not None and d<success_limit
                if ok!=bool(case["original_success"]):raise ValueError("Natural early STOP mismatch")
                output[arm]=dict(header,legal_stop=ok,terminal_distance=d);continue
            local_point=b["detections"][0]["trials"][0]["native"]["goal"]["camera_xyz"][:2]
            xy,theta=pose();c,s=np.cos(theta),np.sin(theta)
            goal=xy+np.array([[c,-s],[s,c]])@local_point
            with torch.no_grad():
                for k,buf in wrapper.policy.named_buffers():buf.copy_(buffers[k])
            wrapper.reset()
            state=SimpleNamespace(_pointnav_policy=wrapper,_depth_image_shape=tuple(flat[pp+"depth_image_shape"]),
                   _pointnav_stop_radius=flat[pp+"pointnav_stop_radius"],_policy_info={},
                   _stop_action=torch.tensor([[0]],device="cuda"),_last_goal=goal+np.array([1.,0.]))
            prev=np.inf;near=0;travel=0.;trace=[];end="budget"
            t0=case["source_t"]+len(b["attempted"])
            for t in range(t0,500):
                xy,theta=pose();rho=float(np.linalg.norm(goal-xy))
                if t>t0 and rho<2.:near+=1
                if near>20:end="revoked";break
                env=dict(cur_dis_to_goal=rho,self=SimpleNamespace(min_distance_xy=prev),np=np)
                prev=rho
                if eval(tools.near[0],env):
                    action=0 if eval(tools.near[1],env) else 1
                else:
                    depth=tools.Depth.get_observation(d_cfg,{"depth":obs["depth"]})
                    state._num_steps=t
                    state._observations_cache=dict(robot_xy=xy,robot_heading=theta,nav_depth=torch.from_numpy(depth[None]).cuda())
                    with torch.inference_mode():action=int(tools.act(state,goal,stop=True).item())
                pos=agent.get_state().position.copy()
                trace.append(dict(t=t,a=action,rho=rho,xyz=pos.tolist()))
                if action==0:end="stop";break
                h.actuate(agent,action,tilt);travel+=float(np.linalg.norm(pos-agent.get_state().position))
                obs=sim.get_sensor_observations()
            terminal=dist(agent.get_state().position)
            success=end=="stop" and terminal is not None and terminal<success_limit
            path=prefix+b["path_m"]+travel
            output[arm]=dict(header,end=end,local_goal=local_point,native_seed=0,legal_stop=success,
                    terminal_distance=terminal,limit=success_limit,local_actions=len(trace),local_m=travel,
                    shortest_m=shortest,full_path_m=path,conditional_spl=shortest/max(path,shortest) if success and max(path,shortest)>0 else 0.,trace=trace)
        return output
    finally:sim.close()


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    own=(a.out/"worker.lock").open("a");fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((a.landmarks/"plan.json").read_text())
    spec=a.out/"design.json"
    config=dict(code=digest(Path(__file__)),plan=digest(a.landmarks/"plan.json"),cameras=digest(a.views/"design.json"),
          reviews=digest(a.reviews/"protocol.json"),seed=0,eligibility="All earlier registered arms of matched cases/controls, regardless of original success, mask overlap or actual point identity. Use actual positive native single-contour review and actual top projected seed-0 point at a reached level camera. Count every skip, early observed original STOP, and all observation actions.",
          intervention="A fresh native fixed-goal controller sees only live depth and odometry. Replay exact prefix and bound physical endpoint. Fresh head, empty blacklist, normal near-count (>20), native pointnav and near STOP to original remaining 500-action budget. No global search continuation after missing goal or revocation. Conditional mechanism check; missing handoffs do not mean episode failure. Distinct from original baseline and complete policy.")
    if not spec.exists():save(spec,config)
    if json.loads(spec.read_text())!=config:raise ValueError("Changed design")
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        meta={v["episode_uid"]:v for v in csv.DictReader(f)}
    ids={x["uid"] for x in plan["cases"]}
    with gzip.open(ROOT/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        seq={z["episode_uid"]:[s["action"] for s in z["rows"]] for z in map(json.loads,f) if z["episode_uid"] in ids}
    lib=common(a)[0];t=None;counts=defaultdict(Counter)
    for i,case in enumerate(plan["cases"]):
        uid=case["uid"];name=f"{i:03d}_{uid.replace(':','_')}.json"
        obs=a.views/name;rev=a.reviews/"rows"/name
        while not rev.exists():time.sleep(4)
        v=json.loads(obs.read_text());q=json.loads(rev.read_text())
        if q["camera_sha"]!=digest(obs):raise ValueError("Review came from different camera")
        path=a.out/name
        if not path.exists():
            out=dict(uid=uid,group=v["group"],t=v["source_t"],original_success=v["original_success"],camera_sha=digest(obs),
                     review_sha=digest(rev),selection=v["selection"],arms={})
            if v["selection"]=="test":
                selections={k:eligible(b,q["measured"][k]) for k,b in v["branches"].items()}
                if any(z in ("test","original_earlier_stop") for z in selections.values()):
                    while True:
                        if a.lock.with_suffix(".priority").exists() or lib.v.free_gpu_mib(a.gpu)<6144:
                            time.sleep(4);continue
                        with a.lock.open("a") as g:
                            fcntl.flock(g,fcntl.LOCK_EX)
                            if a.lock.with_suffix(".priority").exists() or lib.v.free_gpu_mib(a.gpu)<6144:continue
                            if t is None:t=bindings(a.gpu)
                            out["arms"]=episode(v,meta[uid],seq[uid],q,lib,t,a.gpu)
                        break
                else:
                    out["arms"]={k:dict(selection=z,observation_actions=len(v["branches"][k]["attempted"]),observation_path=v["branches"][k]["path_m"]) for k,z in selections.items()}
            save(path,out)
        result=json.loads(path.read_text())
        for k,z in result["arms"].items():
            c=counts[result["group"]+"/"+k];c[z["selection"]]+=1
            if z.get("end"):c["local_"+z["end"]]+=1
            if "legal_stop" in z:c[z["selection"]+"/legal="+str(z["legal_stop"])]+=1
    save(a.out/"summary.json",dict(registered=len(plan["cases"]),counts=counts,design=digest(spec)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("landmarks","views","reviews","library","lock","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2)
    run(p.parse_args())
