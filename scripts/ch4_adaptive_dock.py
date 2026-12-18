"""Conditional post-review docking, exact historical replay, no GT control."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import ch4_view_route as route
from types import SimpleNamespace


def replay_input(task, run):
    """Bind batch input to its episode and recorded fork, with a legacy fallback."""
    if task.get('batch') is True:
        source=json.loads((run/'input.json').read_bytes())
        if any(source[k]!=task[k] for k in ('uid','target','fork')):
            raise ValueError('mismatched batch identity')
        if (type(source['fork']) is not int or source['fork']<0 or
                source['action_hash']!=task['actions_sha256'] or source['dataset_hash']!=task['dataset_sha256']):
            raise ValueError('invalid batch fork or dataset/action fingerprint')
        mask=run/'perception/mask.png'
        if hashlib.sha256(mask.read_bytes()).hexdigest()!=source['mask_sha256']:
            raise ValueError('batch mask mismatch')
        return source,source,mask
    views={v['name']:v for v in json.loads((run/'views/views.json').read_bytes())}
    return views['history_262'],json.loads((run/'views/render.json').read_bytes()),run/'perception/history_262_yolov7_0_mask.png'


def replay_handoff(fork, original, trace, limit):
    if not 0<=fork<len(original)<=limit or 0 in original[:fork]:
        raise ValueError('invalid prefix')
    if fork+len(trace)>limit or any(r['t']!=i or r['action'] not in (1,2,3,4,5)
                                     for i,r in enumerate(trace,fork)):
        raise ValueError('invalid or over-budget trip')
    return fork+len(trace)


def main():
    previous=sys.path[:]
    try:
        return _run()
    finally:
        sys.path[:]=previous


def _run():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","run","trip","review","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    from ch4_final_three import read_round, parse_answer, make_request, sha
    review=json.loads(args.review.read_bytes())
    task=json.loads((args.trip/'result.json').read_bytes())
    batch=task.get('batch') is True
    uid=task['uid'] if batch else 'p53SfW6mjZe:42'
    target=task['target'] if batch else 'couch'
    fork=task['fork'] if batch else 262
    v,render,maskfile=replay_input(task,args.run)
    meta,inputs=read_round(args.trip)
    guarded=(args.trip/'rounds.json').is_file()
    if batch and not guarded:
        raise ValueError("missing batch round ledger")
    if guarded:
        from ch4_stand_guard import StandGuard
        payload,redacted,hashes=(make_request(review['model'],inputs,review['target']) if batch
                                 else make_request(review['model'],inputs))
        if (review['png_sequence']!=hashes or review['request_sha256']!=sha(payload)
                or review['request_redacted']!=redacted):
            raise ValueError("Joint request does not match last-round manifest")
    if (not __debug__ or not review["parse_ok"] or review["submitted"]!=1 or review["target"]!=target
            or review["uid"]!=uid or any(review[k]!=value for k,value in meta.items())
            or parse_answer(review["raw_response"],review["model"],target)!=review["parsed"]
            or review["verdict"]!="positive" or review["parsed"]["verdict"]!="positive"
            or review["parsed"]["same_instance"]!="same"):
        raise ValueError("No matching positive joint review")
    frames={row["t"]:row for row in meta["views"]}
    poses={v["name"]:v for v in json.loads((args.trip/"poses.json").read_bytes())}
    g=json.loads((args.trip/"geometry.json").read_bytes())
    trace=json.loads((args.trip/"trace.json").read_bytes())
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

    idx = next(r for r in geo.read_csv(args.root/"data/episode_master_index.csv") if r["episode_uid"] == uid)
    run, flat, config = run_config(Path(idx["provenance_path"]).with_name("stderr.log"))
    ep, mesh, _, groups, dsha = geo.episode_geometry(idx,run)
    with gzip.open(args.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        original = next(r["rows"] for r in map(json.loads,f) if r["episode_uid"]==uid)
    actions = [r["action"] for r in original]
    if not batch:
        assert len(actions)==500 and all(r["mode"] != "navigate" for r in original[:263])
    budget=int(flat['habitat.environment.max_episode_steps'])
    handoff=replay_handoff(fork,actions,trace,budget)
    if len(frames)!=3 or min(frames)<fork or max(frames)>handoff:
        raise ValueError('review frames outside the trip')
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
    body=None
    checks=[]
    def camera():
        cam=agent.get_state().sensor_states['rgb']
        return cam.position.astype(float),quaternion.as_rotation_matrix(cam.rotation)
    def integrate(obs):
        # Project observed depth on the current floor. Mark free projected
        # rays up to the first observed surface, and separately inflate hits.
        t,R=camera()
        if body is not None:body.observe(obs,t,R,grid)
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
    begin=time.monotonic()
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    try:
        agent=eng.get_agent(0)
        if guarded:
            body=StandGuard(ep,dp,origin,axis,f,cfg.agents[0],run['forward_m'])
            body.params['focal']=f
        assert max(check_start(eng,ep))<1e-5
        p_start=agent.get_state().position.copy()
        prefix_m=0.
        for action in actions[:fork]:
            if task["map_mode"]=="floor":integrate(eng.get_sensor_observations())
            before=agent.get_state().position.copy()
            apply(agent,action,tilt)
            prefix_m+=float(np.linalg.norm(agent.get_state().position-before))
        obs,rgb=observe_rgb_hash()
        assert rgb==v["rgb_sha256"]
        assert hashlib.sha256(obs['depth'].tobytes()).hexdigest()==v["depth_sha256"]
        assert np.linalg.norm(here()[0])<1e-5 and abs(here()[1])<1e-3
        integrate(obs)
        xy0,h0=pose()
        expected=v['mask_sha256'] if batch else g['prior']['mask_sha256']
        assert geo.checksum(maskfile)==expected
        if batch and 'mask_sha256' in g.get('prior',{}):
            assert g['prior']['mask_sha256']==expected
        mask=(cv2.erode(cv2.imread(str(maskfile),0),np.ones((5,5),np.uint8))>0)
        mask&=(obs['depth']>=.5)&(obs['depth']<=5)
        t,R=camera()
        world=t+(grid[mask]*obs['depth'][mask,None])@R.T
        fl=rel(world)
        L,D,H=g['size']
        delta=fl-np.array(g['center'])
        z=world[:,1]-origin[1]
        keep=(abs(delta@g['tangent'])<=L/2+.05)&(abs(delta@g['front'])<=D/2+.05)
        keep&=(z>=max(.12,g.get('bottom_z_m',0.)-.05))&(z<=g.get('bottom_z_m',0.)+H+.05)
        fl,world=fl[keep],world[keep]
        votes=np.zeros(len(fl),int)
        trip_m=0.
        matched=[]
        for i in range(fork,handoff+1):
            if i in frames:
                row=frames[i]
                staged=poses[row['name']]
                color=hashlib.sha256(obs['rgb'][:,:,:3].tobytes()).hexdigest()
                depthhash=hashlib.sha256(obs['depth'].tobytes()).hexdigest()
                assert color==row['rgb_sha256']==staged['rgb_sha256'] and depthhash==staged['depth_sha256'], i
                t,R=camera()
                assert np.linalg.norm(t-staged['position'])<1e-4
                x,yaw=here()
                pitch=math.degrees(math.asin(float(-R[1,2])))
                a,b,c,d=row['pose']
                assert math.dist(x,[a,b])<.001 and abs(route.turn(yaw-c))<.01 and abs(pitch-d)<.01
                pc=(world-t)@R
                dep=-pc[:,2]
                u=np.floor(320+f*pc[:,0]/np.maximum(dep,.01)).astype(int)
                y=np.floor(240-f*pc[:,1]/np.maximum(dep,.01)).astype(int)
                l,top,r,bot=row['bbox']
                inside=(dep>=.5)&(dep<=5)&(u>=l)&(u<r)&(y>=top)&(y<bot)
                hit=abs(obs['depth'][y[inside],u[inside]]-dep[inside])<=.08
                votes[inside]+=hit
                matched.append(dict(t=i,name=row['name'],rgb_sha256=color,depth_sha256=depthhash,
                                    supported=int(hit.sum()),pose=[*x,yaw,pitch]))
            if i==handoff:break
            event=trace[i-fork]
            action=event['action']
            assert event['t']==i and action in (1,2,3,4,5)
            before=agent.get_state().position.copy()
            if action in (1,2,3):
                agent.act(action)
            else:
                apply(agent,action,tilt)
            obs=eng.get_sensor_observations()
            integrate(obs)
            assert math.dist(here()[0],event['position'])<.001
            trip_m+=float(np.linalg.norm(agent.get_state().position-before))
        assert len(matched)==3 and abs(camera()[1][1,2])<.001
        save("replay.json",dict(frames=matched,prefix_m=prefix_m,trip_m=trip_m,handoff=handoff,
             n_box=len(fl),depth_support_hist=np.bincount(votes,minlength=4)))
        # Choose a measured surface point near a connected stand-off region.
        # A robust local medoid suppresses isolated depth leaks. No simulated
        # shortest path, semantic IDs or reference instance coordinates enter.
        from scipy.ndimage import label
        from scipy.spatial import cKDTree
        surface=goal=nearest=None
        if handoff<budget:
            free=feasible()
            dock_start,yaw=here()
            if guarded:
                foot=float(agent.get_state().position[1]-origin[1])
                free=body.route_mask(free,foot,dock_start)
                free[route.cell(dock_start)]=True
                proof=body.assess(dock_start,dock_start,foot)
                checks.append(dict(t=handoff,kind='handoff',xy=dock_start,**proof))
                assert proof['allow'], 'handoff lacks standing support'
            components,_=label(free)
            cc=components[route.cell(dock_start)]
            assert cc!=0, "unknown handoff floor"
            allowed=(np.argwhere(components==cc)-route.O)*route.CELL
            support=fl[votes>0]
            if len(support)<20:raise ValueError("insufficient depth support")
            # Rank robust 5 cm occupied bins, then snap to a real point in that bin.
            bins,inverse,counts=np.unique(np.rint(support/.05).astype(int),axis=0,return_inverse=True,return_counts=True)
            centers=bins*.05
            near=cKDTree(allowed).query(centers)[0]
            valid=(counts>=5)&(near<.55)
            if not valid.any():raise ValueError("no supported surface near a reachable stand-off")
            rank=np.linalg.norm(centers-dock_start,axis=1)+.04/np.sqrt(counts)
            k=np.argmin(np.where(valid,rank,np.inf))
            patch=support[inverse.reshape(-1)==k]
            surface=patch[np.linalg.norm(patch-np.median(patch,axis=0),axis=1).argmin()]
            goal=xy0+np.array([[np.cos(h0),-np.sin(h0)],[np.sin(h0),np.cos(h0)]])@surface
            wrapper.reset()
            state=SimpleNamespace(_pointnav_policy=wrapper,_depth_image_shape=tuple(flat[pp+"depth_image_shape"]),
                  _pointnav_stop_radius=flat[pp+"pointnav_stop_radius"],_policy_info={},_stop_action=torch.tensor([[0]],device="cuda"),
                  _last_goal=goal+np.array([10.,0.]))
            nearest=float(cKDTree(allowed).query(surface)[0])
        last_distance=float("inf")
        near=0
        travelled=0.
        rows=[]
        term="budget"
        for step in range(handoff,budget):
            xy,angle=pose()
            x,yaw=here()
            dist=float(np.linalg.norm(goal-xy))
            location=agent.get_state().position.copy()
            if step>handoff and dist<2.:near+=1
            state._num_steps=step
            offset=surface-x
            error=route.turn(math.degrees(math.atan2(offset[1],offset[0]))-yaw)
            if near>20:
                action=None
                dispatch="near_revoke"
            elif dist<1.:
                if abs(error)>15.01:
                    action=2 if error>0 else 3
                    dispatch="align"
                else:
                    action=0 if dist<=.6 or abs(dist-last_distance)<.1 else 1
                    dispatch="near_stop" if action==0 else "near_forward"
            else:
                depth=HabitatSimDepthSensor.get_observation(dp_sensor,{"depth":obs["depth"]})
                state._observations_cache=dict(robot_xy=xy,robot_heading=angle,nav_depth=torch.from_numpy(depth[None]).cuda())
                with torch.inference_mode():
                    action=int(act(state,goal,stop=True).item())
                dispatch="pointnav"
            row=dict(t=step,action=action,mode=dispatch,cloud_goal_distance=dist,near_count=near,
                     previous_distance=last_distance if np.isfinite(last_distance) else None,
                     position=location,fl=x,yaw=yaw,error_deg=error,heading=angle,path_from_handoff=travelled)
            if guarded and action in (0,1):
                dest=body.step_goal(agent,x) if action==1 else x
                proof=body.assess(x,dest,float(location[1]-origin[1]))
                checks.append(dict(t=step,kind='advance' if action==1 else 'stop',start=x,xy=dest,**proof))
                if not proof['allow']:
                    row.update(proposed=action,action=None,mode='body_veto')
                    rows.append(row)
                    term='body_veto'
                    break
            rows.append(row)
            if action in (None,0):
                term="stop" if action==0 else "revoked"
                break
            if dispatch!="align":last_distance=dist
            assert action in (1,2,3)
            row["collision"]=bool(agent.act(action))
            travelled+=float(np.linalg.norm(agent.get_state().position-location))
            obs=eng.get_sensor_observations()
            if guarded:integrate(obs)
        if guarded:
            save('safety.json',dict(mode='enforce',settings=body.params,profile=checks))
        # Ground truth is queried only after action selection has terminated.
        assert cv2.imwrite(str(out/'terminal.png'),obs['rgb'][:,:,:3][:,:,::-1])
        distance=geo.distance_query(hs,eng.pathfinder,np.concatenate([g0[2] for g0 in groups]))
        final=distance(agent.get_state().position)
        success=term=="stop" and final is not None and final<limit
        total=prefix_m+trip_m+travelled
        shortest=distance(p_start)
        result=dict(uid=uid,surface_fl=surface,goal_episode_xy=goal,nearest_free_distance_m=nearest,
          handoff_t=handoff,t_terminal=rows[-1]['t'] if rows and term!="budget" else budget,termination=term,stop=term=="stop",
          conditional_success=success,terminal_legal_distance=final,threshold=limit,replay_prefix_path_m=prefix_m,
          observation_path_m=trip_m,goal_navigation_path_m=travelled,full_path_m=total,shortest_m=shortest,
          conditional_spl=shortest/max(total,shortest) if success else 0.,rows=rows,matched=matched,
          dataset_sha256=dsha,config=config,actions_sha256=render["action_hash"],
          source=geo.checksum(Path(__file__)),mask=geo.checksum(maskfile),hardware=torch.cuda.get_device_name(),
          geometry_sha256=geo.checksum(args.trip/"geometry.json"),trace_sha256=geo.checksum(args.trip/"trace.json"),
          review_sha256=geo.checksum(args.review),manifest_sha256=meta["manifest_sha256"],
          versions=[hs.__version__,torch.__version__,np.__version__],gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
          policy=PINNED,weight=WEIGHT,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          argv=sys.argv,seed=0,duration_s=time.monotonic()-begin,
          scope="Conditional post-review branch. Fixed measured surface, fresh PointNav, near rule with yaw alignment. No global policy refresh. No GT control.")
        if batch:
            result.update(batch=True,target=target,fork=fork,fork_rgb=rgb,fork_depth=v['depth_sha256'],
                          input_sha256=geo.checksum(args.run/'input.json'),episode_limit=budget)
        else:
            result.update(t262_rgb=rgb,t262_depth=v['depth_sha256'])
        save("result.json",result)
        print(uid,term,success,final,total,result["conditional_spl"],flush=True)
    finally:
        try:
            if body is not None:body.close()
        finally:
            eng.close()


if __name__=="__main__":
    main()
