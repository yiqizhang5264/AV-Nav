"""Registered short-horizon Habitat route probe. No task STOP or semantic control."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import ch4_view_route as route
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "run", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--within-step",action="store_true")
    parser.add_argument("--actual-bearing",action="store_true")
    parser.add_argument("--arm",choices=["native","guard","left","lattice","corridor","intent","fixedpath"],required=True)
    args = parser.parse_args()
    deployed = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    hist = args.root/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json"
    sys.path[:] = [str(deployed), str(args.root/"checkout/beliefmapnav_failure_research/scripts"),
                   str(args.root/"named_review_20261207/scripts"), *filter(None,json.loads(hist.read_text())["paths"])]
    import habitat_sim as hs
    import numpy as np
    import torch
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff, quaternion_rotate_vector
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    from replay_blacklist_pointnav import original_method,PINNED,WEIGHT
    import quaternion, math, cv2, time, random, subprocess
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

    uid = "p53SfW6mjZe:42"
    idx = next(r for r in geo.read_csv(args.root/"data/episode_master_index.csv") if r["episode_uid"] == uid)
    run, flat, config = run_config(Path(idx["provenance_path"]).with_name("stderr.log"))
    ep, mesh, _, groups, dsha = geo.episode_geometry(idx,run)
    views = {v["name"]:v for v in json.loads((args.run/"views/views.json").read_text())}
    render = json.loads((args.run/"views/render.json").read_text())
    with gzip.open(args.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        original = next(r["rows"] for r in map(json.loads,f) if r["episode_uid"]==uid)
    actions = [r["action"] for r in original]
    assert len(actions)==500 and all(r["mode"] != "navigate" for r in original[:263])
    assert hashlib.sha256(bytes(actions)).hexdigest()==render["action_hash"]
    assert dsha==render["dataset_hash"] and hs.__version__.split("+")[0]=="0.2.5"
    for f,expected in PINNED.items():
        assert geo.checksum(deployed/f)==expected, f
    cfg,_ = motion.create_config(hs,idx,ep,mesh,run,flat)
    specs,cam,tilt = sem.camera_and_actions(hs,flat)
    prefix = "habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    dp = {k[len(prefix):]:v for k,v in flat.items() if k.startswith(prefix)}
    depth = hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype="depth",hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[dp["height"],dp["width"]],dp["position"],dp["orientation"],dp["hfov"]
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    agent = eng.get_agent(0)
    start=quaternion_from_coeff(ep["start_rotation"])
    dp_sensor=SimpleNamespace(uuid="depth",min_depth_value=dp["min_depth"],max_depth_value=dp["max_depth"],normalize_depth=dp["normalize_depth"])
    pp="habitat_baselines.rl.policy."
    weights=deployed/flat[pp+"pointnav_policy_path"]
    assert geo.checksum(weights)==WEIGHT
    wrapper=WrappedPointNavResNetPolicy(str(weights))
    act=original_method(deployed,torch,np)
    limit=flat["habitat.task.measurements.success.success_distance"]

    def pose():
        state=agent.get_state()
        local=quaternion_rotate_vector(start.inverse(),state.position-np.asarray(ep["start_position"],dtype=np.float32))
        xy=np.array([-local[2],-local[0]],dtype=np.float32)
        return xy,float(HeadingSensor._quat_to_xy_heading(None,state.rotation.inverse()*start)[0])

    def observe_rgb_hash():
        obs=eng.get_sensor_observations()
        return obs, hashlib.sha256(obs["rgb"][:,:,:3].tobytes()).hexdigest()

    out=args.output
    out.mkdir(exist_ok=False,parents=True)
    v=views['history_262']
    origin=np.array(v['world_position'])
    basis=quaternion.as_rotation_matrix(np.quaternion(*v['camera_wxyz']))
    axis=np.column_stack([-basis[:,2],-basis[:,0]])
    rel=lambda xyz: (np.array(xyz)-origin)@axis
    def save(name,x):
        with (out/name).open("x") as f:
            json.dump(x,f,indent=2,allow_nan=False,default=lambda z:z.tolist())
    def here():
        st=agent.get_state()
        vec=axis.T@(-quaternion.as_rotation_matrix(st.rotation)[:,2])
        return rel(st.position),math.degrees(math.atan2(vec[1],vec[0]))
    f=320/math.tan(math.radians(dp['hfov']/2))
    yy,xx=np.indices((480,640))
    grid=np.stack([(xx+.5-320)/f,(240-yy-.5)/f,-np.ones_like(xx)],axis=2).astype(np.float32)
    obsmap=np.zeros((route.N,route.N),np.uint8)
    visited=np.zeros_like(obsmap)
    known=np.zeros_like(obsmap)
    banned=np.zeros_like(obsmap)
    def camera():
        cam=agent.get_state().sensor_states['rgb']
        return cam.position.astype(float),quaternion.as_rotation_matrix(cam.rotation)
    def integrate(obs):
        # Project observed depth on the current floor. Mark free projected
        # rays up to the first observed surface, and separately inflate hits.
        t,R=camera()
        if abs(t[1]-origin[1]-.88)>.12:
            return
        xyz=rel(t)
        depth=obs['depth'][::5,::4]
        dirs=grid[::5,::4]@R.T
        hit=dirs*np.minimum(depth,5.)[...,None]
        height=t[1]-origin[1]+hit[...,1]
        mask=np.isfinite(depth)&(depth>=.5)
        selected=mask&(depth<5.)&(height>=.5)&(height<=.88)
        blocked=np.rint((xyz+hit[selected]@axis)/route.CELL).astype(int)+route.O
        ok=((blocked>=0)&(blocked<route.N)).all(axis=1)
        obsmap[tuple(blocked[ok].T)]=1
        # One observed ray per sampled column, near horizontal when possible.
        center=np.abs(dirs[...,1])+np.where(mask,0,5)
        cols=np.arange(depth.shape[1])
        rows0=center.argmin(axis=0)
        pixels=hit[rows0,cols][mask[rows0,cols]]
        for e in np.rint((xyz+pixels@axis)/route.CELL).astype(int)+route.O:
            cv2.line(known,route.cell(xyz)[::-1],tuple(e[::-1]),1,1)
        cv2.circle(visited,route.cell(xyz)[::-1],3,1,-1)
    def feasible():
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
        obstacles=cv2.dilate(obsmap,kernel)
        # Previously traversed body centres have direct evidence of occupancy-free space.
        return (((known>0)&(obstacles==0))|((visited>0)&(obsmap==0)))&(banned==0)
    def checks(obs):
        depth=obs['depth']
        t,R=camera()
        h=t[1]-origin[1]+depth*(grid@R[1,:])
        side=[]
        for edge in [xx<32,xx>=608]:
            zlimit=.6/np.maximum(abs(grid[...,0]),1e-5)
            unknown=(~np.isfinite(depth))|(depth<.5)
            intruder=(depth<zlimit)&(abs(h)>.05)&(~unknown)
            side.append(dict(near=int((edge&intruder).sum()),unknown=int((edge&unknown).sum())))
        xyz=(surface-t)@R
        z=-xyz[:,2]
        u=np.floor(f*xyz[:,0]/z+320).astype(int)
        v0=np.floor(-f*xyz[:,1]/z+240).astype(int)
        inside=(z>=.5)&(z<=5.)&(u>=0)&(u<640)&(v0>=0)&(v0<480)
        supported=np.abs(depth[v0[inside],u[inside]]-z[inside])<=.08
        return dict(sides=side,partial_cloud_in_frame=float(inside.mean()),
                    partial_surface_support=float(supported.sum()/len(z)),
                    provisional=bool(not any(m['near']+m['unknown'] for m in side) and
                                     inside.all() and supported.sum()>=len(z)*.25))
    pose_records=[]
    def capture(name,obs):
        cam=agent.get_state().sensor_states['rgb']
        record=dict(name=name,position=cam.position,rotation=list(sem.q_wxyz(cam.rotation)),
                    rgb_sha256=hashlib.sha256(obs['rgb'][:,:,:3].tobytes()).hexdigest(),
                    depth_sha256=hashlib.sha256(obs['depth'].tobytes()).hexdigest())
        pose_records.append(record)
        assert cv2.imwrite(str(out/(name+'.png')),obs['rgb'][:,:,:3][:,:,::-1])
        np.savez_compressed(out/(name+'.npz'),depth=obs["depth"],labels=obs["semantic"])
        return record
    obs=None
    trace=[]
    turns=[]
    def execute(a,mode,**kw):
        nonlocal obs
        if len(trace)>=238:
            raise RuntimeError("suffix budget")
        before=agent.get_state().position.copy()
        collision=bool(agent.act(a)) if a in (1,2,3) else apply(agent,a,tilt)
        obs=eng.get_sensor_observations()
        integrate(obs)
        x,yaw=here()
        row=dict(t=262+len(trace),slot=slot,attempt=attempt,mode=mode,action=a,collision=collision,
                 travel=float(np.linalg.norm(agent.get_state().position-before)),position=x,yaw=yaw,**kw)
        trace.append(row)
        if collision:
            # Do not declare all neighbours blocked when only one advance failed.
            step=.25*np.array([math.cos(math.radians(yaw)),math.sin(math.radians(yaw))])
            banned[route.cell(rel(before)+step)]=1
        return row
    def motor(tgt,grid_ok):
        xy,h=pose()
        x,yaw=here()
        delta=tgt-x
        target=xy+np.array([[np.cos(h0),-np.sin(h0)],[np.sin(h0),np.cos(h0)]])@delta
        depth=HabitatSimDepthSensor.get_observation(dp_sensor,{"depth":obs["depth"]})
        state._num_steps=262+len(trace)
        state._observations_cache=dict(robot_xy=xy,robot_heading=h,nav_depth=torch.from_numpy(depth[None]).cuda())
        with torch.inference_mode():
            action=int(act(state,target,stop=False).item())
        a=route.endpoint_action(action,yaw,delta,grid_ok,x,args.arm!='native',args.arm=='corridor')
        turns.append(dict(t=state._num_steps,slot=slot,attempt=attempt,raw=action,chosen=a,subgoal=tgt,
                          rho=float(np.linalg.norm(delta)),rho_theta=state._policy_info['rho_theta']))
        if a is None or a==0:
            return 'unsafe_forward' if a is None else 'policy_stop'
        row=execute(a,'pointnav' if action==a else 'guard',raw=action,subgoal=tgt)
        if row['collision']:
            return 'collision'
        return None
    def follow(waypoints,target_yaw,final_goal):
        begin=len(trace)
        ready=lambda: route.can_align(here()[0],final_goal,locked,args.within_step)
        for i,sub in enumerate(waypoints):
            last=i==len(waypoints)-1
            recent=[]
            while not ready() and (last or math.dist(here()[0],sub)>.13):
                if len(trace)-begin>=40:
                    return 'action_limit'
                st=here()
                key=(route.cell(st[0]),round(st[1]/30)%12)
                if recent.count(key)>=2:
                    return 'cycle'
                recent.append(key)
                # Each straight segment has a planned entry orientation. An erroneous
                # move at a bend can make the terminal pose unreachable at this step size.
                reason=motor(sub,feasible())
                if reason:
                    return reason
        if not ready():
            return 'endpoint_error'
        actual=here()[0]
        rec['prealign']=dict(t=262+len(trace),position=actual,heading=here()[1],
              intended=route.transport_yaw(center,original,goal,yaw0),
              realized=route.transport_yaw(center,original,actual,yaw0),
              distance=math.dist(actual,final_goal),baselines=[math.dist(actual,a) for a in locked])
        if args.actual_bearing:
            if rec['prealign']['realized'] is None:
                return 'yaw_error'
            target_yaw=rec['prealign']['realized']['discrete']
        rec['alignment_yaw']=target_yaw
        for i in range(6):
            error=route.turn(target_yaw-here()[1])
            if abs(error)<1:
                break
            execute(2 if error>0 else 3,'align')
        return None if abs(route.turn(target_yaw-here()[1]))<1 else 'yaw_error'
    def alt(original,yaw,free):
        # Search feasible replacement stations relative to the original anchor.
        # Project the partial observation only, never query the scene mesh.
        pool=[]
        for c in np.argwhere(free):
            x=route.metric(c)
            if math.dist(original,x)<.066 or any(math.dist(x,a)<.20 for a in reserved if math.dist(a,original)>.001):
                continue
            if math.dist(x,original)>1.5 or math.dist(x,center)<.25:
                continue
            val=route.deviation(x,original,center)
            pool.append((val,tuple(c)))
        for cost,c in sorted(pool):
            x=route.metric(c)
            direction=center-x
            yaw0=round(math.degrees(math.atan2(direction[1],direction[0]))/30)*30
            if args.arm in ('intent','fixedpath'):
                # Carry the planned viewing offset through a change of camera
                # position. Quantize the bearing change, not the absolute bearing
                # of the visible (possibly partial) surface.
                old=center-original
                delta=route.turn(math.degrees(math.atan2(direction[1],direction[0])-math.atan2(old[1],old[0])))
                yaw0=yaw+round(delta/30)*30
            if slot!='L':
                # Reject replacements truncating even the known part of the object.
                co,si=math.cos(math.radians(yaw0)),math.sin(math.radians(yaw0))
                Y=np.array([[co,0,si],[0,1,0],[-si,0,co]])
                X=np.array([[1,0,0],[0,math.sqrt(.75),.5],[0,-.5,math.sqrt(.75)]])
                proj=(surface-origin-axis@x-[0,.88,0])@(basis@Y@X)
                z=-proj[:,2]
                if not ((z>.5)&(abs(proj[:,0]*f)<320*z)&(abs(proj[:,1]*f)<240*z)).all():
                    continue
            # Unseen side bands and features are checked on arrival.
            chain=route.search(free,route.cell(here()[0]),c)
            if chain:
                return x,yaw0,cost
        return None
    begin=time.monotonic()
    try:
        assert max(check_start(eng,ep))<1e-5
        prefix_m=0.
        for action in actions[:262]:
            integrate(eng.get_sensor_observations())
            before=agent.get_state().position.copy()
            apply(agent,action,tilt)
            prefix_m+=float(np.linalg.norm(agent.get_state().position-before))
        obs,rgb=observe_rgb_hash()
        assert rgb==v["rgb_sha256"]
        assert hashlib.sha256(obs['depth'].tobytes()).hexdigest()==v["depth_sha256"]
        assert np.linalg.norm(here()[0])<1e-5 and abs(here()[1])<1e-3
        assert tilt[5]==-30 and tilt[4]==30
        integrate(obs)
        maskfile=args.run/'perception/history_262_yolov7_0_mask.png'
        mask=(cv2.imread(str(maskfile),0)>0)&(obs['depth']>=.5)&(obs['depth']<=5)
        t,R=camera()
        surface=t+(grid[mask]*obs['depth'][mask,None])@R.T
        assert len(surface)>20
        center=rel(np.median(surface,axis=0))
        xy0,h0=pose()
        wrapper.reset()
        state=SimpleNamespace(_pointnav_policy=wrapper,_depth_image_shape=tuple(flat[pp+"depth_image_shape"]),
              _pointnav_stop_radius=flat[pp+"pointnav_stop_radius"],_policy_info={},_stop_action=torch.tensor([[0]],device="cuda"),
              _last_goal=xy0+np.array([10.,0.]))
        goals={'A':([-1.,0.],30),'B':([0.,-.25],60),'C':([0.,-.50],60),'L':([0.,.50],30)}
        order='L' if args.arm=='left' else 'CBA'
        free=feasible()
        np.savez_compressed(out/'initial_map.npz',known=known,occupied=obsmap,visited=visited,free=free)
        trials=[]
        accepted=[]
        locked=[]
        reserved=[np.array(goals[k][0]) for k in order]
        print('anchored',rgb,center,h0,tilt,flush=True)
        for slot in order:
            original0,yaw0=goals[slot]
            original=np.array(original0)
            reached=False
            for attempt in range(1,route.ATTEMPTS+1):
                x,y=here()
                free=feasible()
                rec=dict(slot=slot,attempt=attempt,begin=262+len(trace),start=x,desired=original,
                         desired_yaw=yaw0,occupancy=int(obsmap.sum()),known=int(known.sum()))
                trials.append(rec)
                goal,yaw=original,yaw0
                if attempt==2:
                    last=trials[-2]
                    if last['failure'] in ('no_route','view_gate','yaw_error','policy_stop','cycle','unsafe_forward','action_limit','endpoint_error') or not route.search(free,route.cell(x),route.cell(goal)):
                        candidate=alt(original,yaw0,free)
                        if candidate is None:
                            rec.update(failure='no_replacement')
                            break
                        goal,yaw,rec['deviation']=candidate
                        rec['retry']='replace'
                    else:
                        rec['retry']='detour'
                cells=route.search(free,route.cell(x),route.cell(goal))
                waypoints=route.simplify(free,x,cells,goal) if cells else []
                if args.arm in ('lattice','corridor','intent','fixedpath') and cells:
                    path_yaw=yaw
                    if args.arm=='fixedpath' and rec.get('retry')=='replace':
                        # Controlled ablation. Retain the baseline route cost for
                        # the replacement, only change its final camera alignment.
                        direct=center-goal
                        path_yaw=round(math.degrees(math.atan2(direct[1],direct[0]))/30)*30
                    rec['route_cost_yaw']=path_yaw
                    waypoints,rec['motor_cost'],rec['nodes']=route.lattice(free,x,y,goal,path_yaw)
                rec.update(goal=goal,yaw=yaw,astar_cells=cells,waypoints=waypoints,
                           start_free=bool(free[route.cell(x)]),end_free=bool(free[route.cell(goal)]))
                fail=follow(waypoints,yaw,goal) if waypoints else 'no_route'
                at,yaw_at=here()
                rec.update(failure=fail,error_m=math.dist(at,goal),error_deg=abs(route.turn(yaw_at-rec.get('alignment_yaw',yaw))),
                           arrival=at,actual_yaw=yaw_at)
                if not fail:
                    if slot!='L':
                        execute(5,'tilt')
                    name=slot+str(attempt)
                    rec['frame_t']=262+len(trace)
                    rec['frame']=capture(name,obs)
                    if slot!='L':
                        rec['check']=checks(obs)
                        if not rec['check']['provisional']:
                            rec['failure']='view_gate'
                        execute(4,'restore')
                    if rec['failure'] is None:
                        accepted.append(name)
                        locked.append(at.copy())
                        reserved.append(at.copy())
                        reached=True
                rec['end']=262+len(trace)
                print(slot,attempt,rec['failure'],rec.get('check'),at,yaw_at,flush=True)
                if reached:
                    break
            if not reached:
                break
        save('poses.json',pose_records)
        save('trace.json',trace)
        save('pointnav.json',turns)
        # Separate post-flight diagnostic. No oracle calls before motion terminates.
        audit={}
        for name,(delta,_) in goals.items():
            pt=origin + axis@np.asarray(delta)
            snap=eng.pathfinder.snap_point(pt)
            path=hs.ShortestPath()
            path.requested_start=origin.astype(np.float32)
            path.requested_end=np.asarray(snap,dtype=np.float32)
            exists=eng.pathfinder.find_path(path)
            audit[name]=dict(requested=pt,snapped=np.asarray(snap).tolist(),nearest_error=float(np.linalg.norm(pt-np.asarray(snap))),
                 navigable=bool(eng.pathfinder.is_navigable(pt)),snap_distance=float(path.geodesic_distance) if exists else None)
        save('postflight.json',audit)
        save('result.json',dict(arm=args.arm,uid=uid,order=order,seed=0,fork=262,suffix=len(trace),prefix_m=prefix_m,
          duration_s=time.monotonic()-begin,travel_m=sum(e['travel'] for e in trace),collisions=sum(bool(e['collision']) for e in trace),
          accepted_provisional=accepted,trials=trials,calls=len(turns),guarded=sum(e['mode']=='guard' for e in trace),
          dataset_sha256=dsha,config=config,actions_sha256=render["action_hash"],t262_rgb=rgb,t262_depth=v["depth_sha256"],
          hfov=dp["hfov"],tilt=tilt,initial_goal_offsets=goals,source=geo.checksum(Path(__file__)),
          planner=geo.checksum(Path(route.__file__)),mask=geo.checksum(maskfile),hardware=torch.cuda.get_device_name(),
          versions=[hs.__version__,torch.__version__,np.__version__],gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
          policy=PINNED,weight=WEIGHT,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          argv=sys.argv,scope="Pose execution from a replayed prefix, offline-designed targets. Reconstructed depth occupancy; no semantic feedback, no final review, no task STOP."))
    finally:
        eng.close()


if __name__=="__main__":
    main()
