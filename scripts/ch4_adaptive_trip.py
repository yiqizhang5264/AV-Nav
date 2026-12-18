"""Conditional triplet navigation. No semantic or legal-view feedback."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import ch4_view_route as route
import ch4_trip_geometry as tg
import ch4_adaptive_geometry as ag
from ch4_round_gate import ReviewRounds
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "run", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--method',choices=['fixed','dynamic','filtered'],required=True)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--map',choices=['floor','scan'],required=True)
    parser.add_argument('--cycle-guard',action='store_true')
    parser.add_argument('--actual-arrival',action='store_true')
    parser.add_argument('--contour-audit',action='store_true')
    parser.add_argument('--first-choice',choices=['path','geometry','frontal'],default='path')
    parser.add_argument('--body-mode',choices=['off','shadow','enforce'],default='off')
    parser.add_argument('--station',choices=['A','B','C','ABC','ACB','BAC','BCA','CAB','CBA'])
    parser.add_argument('--exact-ray',action='store_true')
    parser.add_argument('--probe-offset',action='store_true',
                        help='Diagnostic only. On the one retry after an empty ray, test the old nearest-view ranking. Never qualifies for a triplet.')
    parser.add_argument('--history-init',action='store_true')
    parser.add_argument('--batch',action='store_true')
    parser.add_argument('--joint-threshold-m',type=float,help='Live rounds, ray first then minimum angular/radial deviation on the only retry.')
    args = parser.parse_args()
    joint=args.joint_threshold_m is not None
    if joint and not (args.body_mode=='enforce' and args.exact_ray and not args.probe_offset
                      and args.station and len(args.station)==3 and args.history_init
                      and args.method=='filtered' and args.contour_audit and args.actual_arrival):
        parser.error('joint mode needs full sequence, history, filtered geometry, exact rays, enforced body and actual-pose checks')
    if args.probe_offset and not (args.exact_ray and args.body_mode=='enforce' and args.station):
        parser.error('--probe-offset needs enforced body checks and exact-ray stations')
    if args.body_mode!='off' or args.station or args.exact_ray or args.history_init:
        assert args.station and args.body_mode!='off' and args.map=='floor'
        assert (args.method=='fixed' or joint) and args.contour_audit
        import ch4_stand_guard as guard
    body=None
    enforce=args.body_mode=='enforce'
    safety=[]
    args.arm='corridor'
    args.terminal_constraint=True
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

    batch=args.batch
    source=json.loads((args.run/'input.json').read_bytes()) if batch else None
    uid=source['uid'] if batch else "p53SfW6mjZe:42"
    fork=source['fork'] if batch else 262
    target=source['target'] if batch else 'couch'
    track_id='t%d_mask0'%fork
    idx = next(r for r in geo.read_csv(args.root/"data/episode_master_index.csv") if r["episode_uid"] == uid)
    run, flat, config = run_config(Path(idx["provenance_path"]).with_name("stderr.log"))
    ep, mesh, _, groups, dsha = geo.episode_geometry(idx,run)
    if batch:
        render=source
        assert source['raw_category']==idx['target_category']
    else:
        views = {v["name"]:v for v in json.loads((args.run/"views/views.json").read_text())}
        render = json.loads((args.run/"views/render.json").read_text())
    with gzip.open(args.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        original = next(r["rows"] for r in map(json.loads,f) if r["episode_uid"]==uid)
    actions = [r["action"] for r in original]
    assert 0<=fork<len(actions)<=500 and 0 not in actions[:fork]
    if not batch:assert len(actions)==500 and all(r["mode"] != "navigate" for r in original[:263])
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
    v=source if batch else views['history_262']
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
        ok=(((known>0)&(obstacles==0))|((visited>0)&(obsmap==0)))&(banned==0)
        if args.actual_arrival:
            # A partial collision can put the body in the same 5cm cell as the denied command.
            ok[route.cell(here()[0])]=True
        return ok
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
        if len(trace)>=500-fork:
            raise RuntimeError("suffix budget")
        before=agent.get_state().position.copy()
        collision=bool(agent.act(a)) if a in (1,2,3) else apply(agent,a,tilt)
        obs=eng.get_sensor_observations()
        integrate(obs)
        x,yaw=here()
        row=dict(t=fork+len(trace),slot=slot,attempt=attempt,mode=mode,action=a,collision=collision,
                 travel=float(np.linalg.norm(agent.get_state().position-before)),position=x,yaw=yaw,**kw)
        trace.append(row)
        if joint:row['round_id']=rounds.round
        if collision:
            # Do not declare all neighbours blocked when only one advance failed.
            step=.25*np.array([math.cos(math.radians(yaw)),math.sin(math.radians(yaw))])
            banned[route.cell(rel(before)+step)]=1
        return row
    def foot():
        return float(agent.get_state().position[1]-origin[1])
    def profile(x,goal,kind):
        result=body.assess(x,goal,foot())
        safety.append(dict(t=fork+len(trace),kind=kind,slot=slot,attempt=attempt,start=x,xy=goal,**result))
        return result['allow'] or not enforce
    def motor(tgt,grid_ok,tracking=False):
        xy,h=pose()
        x,yaw=here()
        delta=tgt-x
        target=xy+np.array([[np.cos(h0),-np.sin(h0)],[np.sin(h0),np.cos(h0)]])@delta
        depth=HabitatSimDepthSensor.get_observation(dp_sensor,{"depth":obs["depth"]})
        state._num_steps=fork+len(trace)
        state._observations_cache=dict(robot_xy=xy,robot_heading=h,nav_depth=torch.from_numpy(depth[None]).cuda())
        with torch.inference_mode():
            action=int(act(state,target,stop=False).item())
        a=route.endpoint_action(action,yaw,delta,grid_ok,x,args.arm!='native',args.arm=='corridor')
        if tracking:
            a=route.tracked_action(yaw,delta,grid_ok,x)
        turns.append(dict(t=state._num_steps,slot=slot,attempt=attempt,raw=action,chosen=a,subgoal=tgt,
                          rho=float(np.linalg.norm(delta)),rho_theta=state._policy_info['rho_theta'],tracking=tracking))
        if a is None or a==0:
            return 'unsafe_forward' if a is None else 'policy_stop'
        if body is not None and a==1:
            dest=body.step_goal(agent,x)
            if not profile(x,dest,'advance'):
                banned[route.cell(dest)]=1
                turns[-1]['veto']=True
                return 'body_step' if safety[-1]['hit'] else 'unknown_step'
        row=execute(a,'pointnav' if action==a else 'guard',raw=action,subgoal=tgt)
        if row['collision']:
            return 'collision'
        return None
    def real_aim(x):
        valid=tg.aims(g,x)
        near=vox[(abs(vox[:,0]-x[0])<1.3)&(abs(vox[:,1]-x[1])<1.3)]
        return next((s for s in valid if tg.band_clear(g,x,s,near)),None)
    def follow(waypoints,goal):
        begin=len(trace)
        def ready():
            at=here()[0]
            distinct=not args.contour_audit or all(math.dist(at,p)>=.15 for p in invalid)
            if exact and guard.ray_error(g,at,goals[slot]['angle'])['cross_m']>route.CELL:return False
            return distinct and route.can_align(at,goal,locked,True) and real_aim(at)
        for i,sub in enumerate(waypoints):
            recent=[]
            tracking=False
            while not ready() and math.dist(here()[0],sub)>.11:
                if len(trace)-begin>=40:return 'action_limit'
                st=here()
                key=(route.cell(st[0]),round(st[1]/30)%12)
                if args.cycle_guard and key in recent:tracking=True
                if recent.count(key)>=3 or (not args.cycle_guard and recent.count(key)>=2):return 'cycle'
                recent.append(key)
                reason=motor(sub,feasible(),tracking)
                if args.actual_arrival and reason=='collision' and ready():
                    rec['partial_arrival']=True
                    break
                if reason:return reason
        shot=ready()
        if not shot:return 'endpoint_error'
        if body is not None and not profile(here()[0],here()[0],'arrive'):return 'body_arrival'
        rec['aim']=shot
        for i in range(6):
            error=route.turn(shot['yaw']-here()[1])
            if abs(error)<1:break
            execute(2 if error>0 else 3,'align')
        return None if abs(route.turn(shot['yaw']-here()[1]))<1 else 'yaw_error'
    def choose(free,slot,invalid):
        pos,yaw=here()
        pool,stat=tg.shortlist(g,pos,free,goals[slot],vox,locked,invalid)
        if body is not None:
            # Inspect the best conventional candidates before altering any planning mask.
            rec['original_candidates']=[]
            for item in pool:
                x=item['xy']
                profile(x,x,'inspect')
                rec['original_candidates'].append(dict(xy=x,angle=item['angle'],allow=safety[-1]['allow'],
                    supported=safety[-1]['supported'],raw=safety[-1]['raw']['n'],tsdf=safety[-1]['tsdf']['n']))
            if enforce:
                filtered_map=body.route_mask(free,foot(),pos)
                rec['rejected_cells']=int((free&~filtered_map).sum())
                free=filtered_map
            if exact:
                pool,stat=guard.ray_candidates(g,goals[slot],free,invalid,locked,real_aim)
                # Diagnose empty intersections independently of the path finder.
                # Keep the old candidates, action order, gates and retry budget.
                if not pool:
                    rec['ray_audit']=guard.explain_ray(g,goals[slot],free,invalid,locked)
            elif enforce:
                pool,stat=tg.shortlist(g,pos,free,goals[slot],vox,locked,invalid)
        rec['screen']=stat
        rec['unreachable']=[]
        for v1 in pool:
            x=v1['xy']
            if body is not None and not profile(x,x,'candidate'):continue
            chain=route.search(free,route.cell(pos),route.cell(x))
            if not chain:continue
            def terminal(pt):
                aim=real_aim(pt)
                good=bool(aim and abs(route.turn(aim['yaw']-v1['yaw']))<1 and
                     (not args.contour_audit or all(math.dist(pt,p)>=.15 for p in invalid)) and
                     all(math.dist(pt,q)>=.20 for q in locked))
                if good and exact:
                    good=guard.ray_error(g,pt,goals[slot]['angle'])['cross_m']<=route.CELL
                if good and enforce:
                    good=profile(pt,pt,'terminal')
                if not good and len(rec.get('filtered_endpoints',[]))<50:
                    rec.setdefault('filtered_endpoints',[]).append(pt)
                return good
            wp,cost,nodes=route.lattice(free,pos,yaw,x,v1['yaw'],
                                      terminal=terminal if args.terminal_constraint else None)
            endpoint=wp[-1] if wp else None
            if not wp or not real_aim(endpoint) or any(math.dist(endpoint,q)<.20 for q in locked):
                rec['unreachable'].append(dict(xy=x,nodes=nodes,endpoint=endpoint))
                continue
            rec.update(station=v1,waypoints=wp,astar=chain,planned_actions=cost,nodes=nodes)
            return wp,x
        return [],None
    def visible_features(obs):
        # Depth reprojection support in two separate height bands of the original instance.
        t,R=camera()
        xyz=(surface-t)@R
        z=-xyz[:,2]
        u=np.floor(f*xyz[:,0]/z+320).astype(int)
        v0=np.floor(-f*xyz[:,1]/z+240).astype(int)
        h=surface[:,1]-origin[1]
        valid=(z>=.5)&(z<=5.)&(u>=0)&(u<640)&(v0>=0)&(v0<480)
        support=valid.copy()
        support[valid]&=abs(obs["depth"][v0[valid],u[valid]]-z[valid])<=.08
        masks=[abs(h-g['seat'])<=.065,h>=g['seat']+.10]
        if batch:
            mid=np.median(h)
            masks=[h<=mid,h>=mid]
        return [dict(n=int(b.sum()),support=float(support[b].mean()) if b.any() else 0) for b in masks]
    def world_points(depth):
        t,R=camera()
        xyz=t+(grid*depth[...,None])@R.T
        return np.concatenate((relview(xyz),(xyz[:,:,1]-origin[1])[...,None]),axis=-1)
    def relview(xyz):
        return (xyz-origin)@axis
    def observe(g,obs,name,box):
        nonlocal hist,predictor
        if args.method=='fixed' and not args.contour_audit:return g,dict(update=False,reason='frozen')
        start_t=time.monotonic()
        roi=np.ones((480,640),bool)
        sam={}
        if args.method=='filtered' or args.contour_audit:
            if predictor is None:
                weight=deployed/'data/mobile_sam.pt'
                assert geo.checksum(weight)==ag.SAM_SHA
                stnp,stpy=np.random.get_state(),random.getstate()
                with torch.random.fork_rng():
                    from mobile_sam import SamPredictor,sam_model_registry
                    predictor=SamPredictor(sam_model_registry['vit_t'](checkpoint=str(weight)).cuda().eval())
                np.random.set_state(stnp)
                random.setstate(stpy)
            t,R=camera()
            uv=ag.projected_mask_seed(surface,t,R,obs['depth'],f)
            roi,sam=ag.mask_gate(predictor,obs['rgb'][:,:,:3],uv,box)
            assert cv2.imwrite(str(out/(name+'_association.png')),roi.astype(np.uint8)*255)
            if args.contour_audit:
                sam['component']=ag.component_check(roi,uv)
                if joint and not (sam.get('passed',False) and sam['component']['ok']):
                    return g,dict(update=False,reason='invalid_instance',sam=sam,seconds=time.monotonic()-start_t)
                if args.method=='fixed':
                    return g,dict(update=False,reason='frozen',sam=sam,seconds=time.monotonic()-start_t)
                if args.method=='dynamic':roi=np.ones_like(roi,dtype=bool)
        counts,bins,valid=ag.strip_sample(g,world_points(obs['depth']),obs['depth'],roi)
        np.savez_compressed(out/(name+'_usage.npz'),bins=bins,valid=valid)
        hist+=counts
        proposal,stats=ag.estimate(g,hist)
        if not valid.any():
            proposal=g
            stats.update(update=False,reason='no_new_evidence')
        stats.update(n=int(valid.sum()),before=g['center'],after=proposal['center'],size=proposal['size'],
             seconds=time.monotonic()-start_t,sam=sam)
        return proposal,stats
    begin=time.monotonic()
    try:
        if args.body_mode!='off':
            body=guard.StandGuard(ep,dp,origin,axis,f,cfg.agents[0],run['forward_m'])
            body.params['focal']=f
        assert max(check_start(eng,ep))<1e-5
        prefix_m=0.
        for action in actions[:fork]:
            if args.map=='floor':integrate(eng.get_sensor_observations())
            before=agent.get_state().position.copy()
            apply(agent,action,tilt)
            prefix_m+=float(np.linalg.norm(agent.get_state().position-before))
        obs,rgb=observe_rgb_hash()
        assert rgb==v["rgb_sha256"]
        assert hashlib.sha256(obs['depth'].tobytes()).hexdigest()==v["depth_sha256"]
        assert np.linalg.norm(here()[0])<1e-5 and abs(here()[1])<1e-3
        assert tilt[5]==-30 and tilt[4]==30
        integrate(obs)
        maskfile=args.run/('perception/mask.png' if batch else 'perception/history_262_yolov7_0_mask.png')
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
        g=ag.initialize(args.prior)
        assert geo.checksum(maskfile)==g['prior']['mask_sha256']
        assert geo.checksum(args.run/('views/current.npz' if batch else 'views/history_262.npz'))==g['prior']['depth_file_sha256']
        if batch:
            assert all(g['prior'][key]==source[key] for key in ('uid','target','fork','mask_sha256'))
        if args.history_init:
            try:
                g.update(body.history_init(grid,args.prior))
            except ValueError as exc:
                if not batch:raise
                g['history_unresolved']=str(exc)
        save('initial_geometry.json',g)
        pts=world_points(obs['depth'])
        hist,_,_=ag.strip_sample(g,pts,obs['depth'],mask)
        if joint:
            rounds=ReviewRounds(g['center'],threshold_m=args.joint_threshold_m)
        if joint and 'strip_support' in g:
            # The initial support already contains the fork frame.
            lo=100+round(10*g['span'][0])
            counts=g['strip_support']
            hist[:]=0
            hist[lo:lo+len(counts)]=counts
            assert np.allclose(ag.estimate(g,hist)[0]['center'],g['center'])
        vox=pts[::4,::4].reshape(-1,3)
        vox=vox[(vox[:,2]>.05)&(vox[:,2]<2)&(np.linalg.norm(vox[:,:2],axis=1)<5.)]
        predictor=None
        if args.map=='scan':
            slot='scan'
            attempt=0
            for _ in range(12):execute(2,'floor_only')
            assert abs(here()[1])<.001 and np.linalg.norm(here()[0])<1e-4
        initial_free=feasible().copy()
        np.savez_compressed(out/'start_floor.npz',free=initial_free)
        local=rel(surface)-g['center']
        L,D,H=g['size']
        filtered=(abs(local@g['tangent'])<L/2)&(abs(local@g['front'])<D/2+.06)&(abs(surface[:,1]-origin[1]-g.get('bottom_z_m',0.)-H/2)<H/2)
        surface=surface[filtered]
        if len(surface)<.75*mask.sum():raise ValueError('insufficient_instance_geometry')
        goals=tg.ideal(g)
        initial_goals=goals
        locked=[]
        trials=[]
        accepted=[]
        free=feasible()
        provisional={}
        for slot,wanted in goals.items():
            pool,st=tg.shortlist(g,here()[0],free,wanted,vox,[p['xy'] for p in provisional.values()],[])
            if pool:provisional[slot]=pool[0]
        if len(provisional)==3:
            order,costs=tg.order_triplet(g,free,provisional,here()[0])
            if args.first_choice!='path':
                # Compare origin choices without inserting case-specific waypoints.
                first=min(provisional,key=lambda k:provisional[k]['dev'] if args.first_choice=='geometry' else abs(goals[k]['angle']))
                order=min((p for p in costs if p[0]==first),key=costs.get)
        else:
            order,costs='',{}
        if args.station:
            order=args.station
        save('plan.json',dict(ideal=goals,stations=provisional,order=order,path_costs=costs,
                              n_support=len(surface),mask_pixels=int(mask.sum())))
        print('order',order,costs,flush=True)
        pending=list(order)
        while pending:
            slot=pending.pop(0)
            # Match the slot order, recompute the unvisited poses, keep the executed prefix.
            goals=tg.ideal(g)
            invalid=[]
            for attempt in range(1,route.ATTEMPTS+1):
                rec=dict(slot=slot,attempt=attempt,begin=fork+len(trace),start=here()[0],ideal=goals[slot])
                probe=(args.probe_offset and attempt==2 and 'ray_audit' in trials[-1])
                exact=args.exact_ray and not probe and not (joint and attempt==2)
                if joint:
                    rec.update(round_id=rounds.round,selection='ray' if exact else 'minimum_deviation')
                if probe:rec['offset_probe']=True
                trials.append(rec)
                wp,goal=choose(feasible(),slot,invalid)
                fail=follow(wp,goal) if wp else 'no_route'
                at,yaw_at=here()
                rec.update(failure=fail,error_m=math.dist(at,goal) if goal is not None else None,
                           arrival=at,actual_yaw=yaw_at,range_angle=tg.polar(g,at))
                if body is not None:
                    rec['achieved']=guard.ray_error(g,at,goals[slot]['angle'])
                if not fail:
                    pitch=rec['aim']['pitch']
                    if pitch:execute(5,'tilt')
                    name=slot+str(attempt)
                    if joint:name='r%d_%s'%(rounds.round,name)
                    rec['frame_t']=fork+len(trace)
                    rec['frame']=capture(name,obs)
                    rec['check']=checks(obs)
                    rec['features']=visible_features(obs)
                    final=tg.frame(g,at,yaw_at,pitch)
                    if not (final and rec['check']['provisional'] and min(f1['support'] for f1 in rec['features'])>=.2):
                        rec['failure']='view_gate'
                    else:
                        accepted.append(dict(name=name,pose=[*at,yaw_at,pitch],bbox=final['bbox'],t=rec['frame_t'],
                            rgb_sha256=rec['frame']['rgb_sha256'],valid=True))
                        locked.append(at.copy())
                        g,rec['update']=observe(g,obs,name,final['bbox'])
                        print('update',name,g['center'],g['size'],flush=True)
                        if body is not None:
                            sam=rec['update']['sam']
                            if not (sam.get('passed',False) and sam['component']['ok']):
                                rec['failure']='instance_gate'
                                accepted.pop()
                                locked.pop()
                    if pitch:execute(4,'restore')
                    if probe and not rec['failure']:
                        rec['probe_capture']=accepted.pop()
                        rec['probe_capture']['valid']=False
                        locked.pop()
                        rec['failure']='off_ray_diagnostic_only'
                rec['end']=fork+len(trace)
                print(slot,attempt,rec['failure'],rec.get('check'),rec.get('features'),at,yaw_at,flush=True)
                if joint:
                    ok=rec['failure'] is None
                    frame=name if 'frame_t' in rec else None
                    if ok:
                        accepted[-1].update(round_id=rounds.round,track_id=track_id,uid=uid,
                                            station=slot,nominal_angle=goals[slot]['angle'])
                    rec['outcome']=rounds.record(goals[slot]['angle'],frame,g['center'],
                        reliable=ok and bool(rec['update'].get('update')),valid=ok)
                    if rec['outcome']=='restart':
                        accepted.clear()
                        locked.clear()
                        pending=list(order)
                        break
                if not rec['failure']:break
                if goal is not None:invalid.append(goal)
                if 'frame_t' in rec:invalid.append(at)
            if rec['failure']:break
        validate=[]
        for item in accepted:
            pos=np.array(item['pose'][:2])
            box=tg.frame(g,pos,*item['pose'][2:])
            gate=box is not None
            if args.contour_audit:
                contour=next(t['update']['sam']['component'] for t in trials if t.get('frame_t')==item['t'])
                gate=contour['ok'] and (not joint or box is not None)
                if gate:item['bbox']=contour['bbox']
            item['valid']=gate
            validate.append(dict(name=item['name'],valid=gate,final_projection=box))
        if body is not None:
            save('safety.json',dict(mode=args.body_mode,profile=safety,settings=body.params,
                 history_frames=len(body.history),surface_engine=geo.checksum(deployed/'vlfm/mapping/openfusion/state.py'),
                 closed_loop=geo.checksum(Path(guard.__file__)),map_band=[.50,.88],actual_ray_cross_m=route.CELL if args.exact_ray else None))
        save('geometry.json',g)
        save('recheck.json',validate)
        save('poses.json',pose_records)
        save('trace.json',trace)
        save('pointnav.json',turns)
        if joint:
            names=[p['name'] for p in accepted if p['valid']]
            certified=rounds.finish(names) if rounds.state=='recheck' else ()
            ledger=dict(round_id=rounds.round,uid=uid,track_id=track_id,state=rounds.state,
                        threshold_m=rounds.threshold,events=rounds.log,certified=certified)
            save('rounds.json',ledger)
            if certified:
                assert len(accepted)==3 and set(names)==set(certified)
                save('review_manifest.json',dict(uid=uid,round_id=rounds.round,track_id=track_id,views=accepted,target=target,
                     rounds_sha256=geo.checksum(out/'rounds.json')))
        elif not args.probe_offset and len(accepted)==3 and all(t['valid'] for t in accepted):
            save('review_manifest.json',dict(uid=uid,round_id=out.name,track_id='t262_mask0',views=accepted))
        save('result.json',dict(arm=args.method,map_mode=args.map,controller=args.arm,uid=uid,order=order,seed=0,batch=batch,target=target,fork=fork,suffix=len(trace),prefix_m=prefix_m,
          duration_s=time.monotonic()-begin,travel_m=sum(e['travel'] for e in trace),collisions=sum(bool(e['collision']) for e in trace),
          accepted_provisional=accepted,trials=trials,calls=len(turns),guarded=sum(e['mode']=='guard' for e in trace),
          dataset_sha256=dsha,config=config,actions_sha256=render["action_hash"],**({'fork_rgb':rgb,'fork_depth':v['depth_sha256']} if batch else {'t262_rgb':rgb,'t262_depth':v['depth_sha256']}),
          hfov=dp["hfov"],tilt=tilt,initial_goal_offsets=initial_goals,source=geo.checksum(Path(__file__)),
          planner=geo.checksum(Path(route.__file__)),mask=geo.checksum(maskfile),hardware=torch.cuda.get_device_name(),
          versions=[hs.__version__,torch.__version__,np.__version__],gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
          policy=PINNED,weight=WEIGHT,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          update_source=geo.checksum(Path(ag.__file__)),prior_sha=geo.checksum(args.prior/'geometry.json'),
          sam_sha=ag.SAM_SHA if args.method=='filtered' or args.contour_audit else None,
          final_gate='observed_component' if args.contour_audit else 'final_obb',
          free_sha=hashlib.sha256(initial_free.tobytes()).hexdigest(),recheck=validate,
          cycle_guard=args.cycle_guard,tracking_steps=sum(int(t['tracking']) for t in turns),
          argv=sys.argv,scope="Replay to t%d, conditional RGB-D triplet navigation. No ground truth feedback, joint review and terminal branch separate."%fork))
    except (ValueError,RuntimeError) as exc:
        if not batch or str(exc) not in ('no nominal range','insufficient_instance_geometry','suffix budget'):raise
        save('trace.json',trace)
        save('result.json',dict(uid=uid,batch=True,fork=fork,target=target,status='incomplete',failure=str(exc),
             suffix=len(trace),travel_m=sum(p['travel'] for p in trace),collisions=sum(bool(p['collision']) for p in trace),
             dataset_sha256=dsha,actions_sha256=render['action_hash'],trials=trials if 'trials' in locals() else [],
             argv=sys.argv,accepted_provisional=[],commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
        print(uid,str(exc))
    finally:
        if body is not None:body.close()
        eng.close()


if __name__=="__main__":
    main()
