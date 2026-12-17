"""Post-hoc only. Freeze the observed actions. Audit which depth returns the 2D collision map kept.
No pathfinder queries or semantic labels are used. No policy is called.
"""
import argparse, gzip, hashlib, json, math, subprocess, sys
from pathlib import Path
import ch4_view_route as route
from ch4_body_clearance import DepthAudit

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--body',action='store_true',help='Keep original height band and observe 3D independently')
    for arg in ['root','run','frozen','output']:
        ap.add_argument(arg,type=Path)
    args=ap.parse_args()
    results={'audit_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             'source':sha(Path(__file__)),'argv':sys.argv}
    deployed=Path('/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b')
    hist=args.root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    sys.path[:]=[str(deployed),str(args.root/'checkout/beliefmapnav_failure_research/scripts'),
                 str(args.root/'named_review_20261207/scripts'),*filter(None,json.loads(hist.read_bytes())['paths'])]
    import habitat_sim as hs
    import numpy as np, quaternion, cv2
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply
    uid="p53SfW6mjZe:42"
    idx=next(r for r in geo.read_csv(args.root/'data/episode_master_index.csv') if r['episode_uid']==uid)
    run,flat,config=run_config(Path(idx['provenance_path']).with_name('stderr.log'))
    ep,mesh,_,groups,dsha=geo.episode_geometry(idx,run)
    v=next(x for x in json.loads((args.run/'views/views.json').read_bytes()) if x['name']=='history_262')
    with gzip.open(args.root/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        raw=next(x['rows'] for x in map(json.loads,f) if x['episode_uid']==uid)
    actions=[x['action'] for x in raw]
    cfg,_=motion.create_config(hs,idx,ep,mesh,run,flat)
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    prefix='habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.'
    dp={k[len(prefix):]:value for k,value in flat.items() if k.startswith(prefix)}
    depth=hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype='depth',hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[dp['height'],dp['width']],dp['position'],dp['orientation'],dp['hfov']
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    eng=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    agent=eng.get_agent(0)
    origin=np.array(v['world_position'])
    basis=quaternion.as_rotation_matrix(np.quaternion(*v['camera_wxyz']))
    axis=np.column_stack([-basis[:,2],-basis[:,0]])
    rel=lambda xyz:(np.array(xyz)-origin)@axis
    f=320/math.tan(math.radians(dp['hfov']/2))
    yy,xx=np.indices((480,640))
    grid=np.stack([(xx+.5-320)/f,(240-yy-.5)/f,-np.ones_like(xx)],axis=2).astype(np.float32)
    bands=[.50] if args.body else [.50,.20]
    body=None
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    def integrate(obs):
        camera=agent.get_state().sensor_states['rgb']
        t=camera.position.astype(float)
        R=quaternion.as_rotation_matrix(camera.rotation)
        if body is not None:body.observe(obs,t,R,grid)
        if abs(t[1]-origin[1]-.88)>.12:return
        xy=rel(t)
        z=obs['depth'][::5,::4]
        dirs=grid[::5,::4]@R.T
        hit=dirs*np.minimum(z,5.)[...,None]
        h=t[1]-origin[1]+hit[...,1]
        valid=np.isfinite(z)&(z>=.5)
        for lower,obstacles in maps.items():
            ok=valid&(z<5.)&(h>=lower)&(h<=.88)
            blocked=np.rint((xy+hit[ok]@axis)/route.CELL).astype(int)+route.O
            inside=((blocked>=0)&(blocked<route.N)).all(axis=1)
            obstacles[tuple(blocked[inside].T)]=1
        center=np.abs(dirs[...,1])+np.where(valid,0,5)
        cols=np.arange(z.shape[1])
        rows0=center.argmin(axis=0)
        pixels=hit[rows0,cols][valid[rows0,cols]]
        for e in np.rint((xy+pixels@axis)/route.CELL).astype(int)+route.O:
            cv2.line(known,route.cell(xy)[::-1],tuple(e[::-1]),1,1)
        cv2.circle(visited,route.cell(xy)[::-1],3,1,-1)
    def free(lower):
        obsmap=maps[lower]
        ok=(((known>0)&(cv2.dilate(obsmap,kernel)==0))|((visited>0)&(obsmap==0)))&(banned==0)
        if result.get('actual_arrival') or '--actual-arrival' in result['argv']:ok[route.cell(rel(agent.get_state().position))]=True
        return ok
    def inspect(x0,x1):
        pts={'start':x0,'end':x1,**goals}
        cells={k:route.cell(x) for k,x in pts.items()}
        out={}
        for lower,m in maps.items():
            fr=free(lower)
            hits=np.argwhere(m)
            out[str(lower)]={'step_clear':route.clear(fr,x0,x1),
                'details':{k:dict(free=bool(fr[c]),seen=bool(known[c]),visited=bool(visited[c]),
                        hit=bool(m[c]),ban=bool(banned[c]),nearest_hit_m=route.CELL*float(np.linalg.norm(hits-c,axis=1).min()))
                           for k,c in cells.items()}}
        return out
    results.update(uid=uid,dataset_sha256=dsha,habitat=hs.__version__,depth_lowers_m=bands,
                   scope='Paired depth-map diagnostic on frozen actions, no controller or STOP inference.')
    if args.body:
        results.update(scope='Frozen body and step audit, only the original 2D band, geometry-only CFState plus raw depth; no policy actions.',
                       adapter_sha=sha(Path(__file__).with_name('ch4_body_clearance.py')),
                       state_sha=sha(deployed/'vlfm/mapping/openfusion/state.py'),
                       params_sha=sha(deployed/'config/openspace/build.py'))
    try:
        for name in ['guard_fixed','contour_fixed','contour_filtered']:
            folder=args.frozen/name
            result=json.loads((folder/'result.json').read_bytes())
            trace=json.loads((folder/'trace.json').read_bytes())
            assert dsha==result['dataset_sha256'] and result['uid']==uid and result['versions'][0]==hs.__version__
            assert result['actions_sha256']==hashlib.sha256(bytes(actions)).hexdigest()
            goals={'station'+str(t['attempt']):t['station']['xy'] for t in result['trials'] if t['slot']=='A'}
            known=np.zeros((route.N,route.N),np.uint8)
            maps={k:np.zeros_like(known) for k in bands}
            banned,visited=np.zeros_like(known),np.zeros_like(known)
            audit=dict(parent_commit=result['commit'],trace_sha=sha(folder/'trace.json'),config=result['config'],
                       stations=goals,events={},blocked_steps=[],max_xy_m=0.)
            results[name]=audit
            if args.body:
                body=DepthAudit(ep,dp,origin,axis,f,cfg.agents[0],run['forward_m'])
                audit.update(params=body.params,station_checks=[],advances=[])
            assert max(check_start(eng,ep))<1e-5
            for a in actions[:262]:
                if result['map_mode']=='floor':integrate(eng.get_sensor_observations())
                apply(agent,a,tilt)
            obs=eng.get_sensor_observations()
            assert hashlib.sha256(obs['depth'].tobytes()).hexdigest()==v['depth_sha256']
            assert hashlib.sha256(obs['rgb'][:,:,:3].tobytes()).hexdigest()==v['rgb_sha256']
            integrate(obs)
            for i,row in enumerate(trace):
                before=rel(agent.get_state().position)
                if args.body:
                    foot=float(agent.get_state().position[1]-origin[1])
                    for station in result['trials']:
                        if station['begin']!=row['t']:continue
                        x=np.array(station['station']['xy'])
                        info=body.check(x,x,foot)
                        audit['station_checks'].append(dict(t=row['t'],slot=station['slot'],
                            attempt=station['attempt'],xy=x.tolist(),grid2d=bool(free(.50)[route.cell(x)]),**info))
                if (i==0 and result['map_mode']=='floor') or (i==12 and result['map_mode']=='scan'):
                    ref=np.load(folder/'start_floor.npz')['free']
                    assert np.array_equal(ref,free(.50))
                    audit['floor_match']=True
                    audit['initial']=inspect(before,before)
                if row['action']==1:
                    angle=math.radians(row['yaw'])
                    dest=before+.25*np.array([math.cos(angle),math.sin(angle)])
                    info=inspect(before,dest)
                    if args.body:
                        proposed=body.step_goal(agent,before)
                        assert math.dist(dest,proposed)<1e-5
                        profile=body.check(before,proposed,foot)
                        audit['advances'].append(dict(t=row['t'],slot=row['slot'],collision=row['collision'],
                            grid2d=info['0.5']['step_clear'],xy=proposed.tolist(),foot=foot,**profile))
                    if row['collision'] or (not args.body and not info['0.2']['step_clear']):
                        audit['events'][row['t']]=dict(collision=row['collision'],slot=row['slot'],cells=info)
                    if not args.body and not row['collision'] and not info['0.2']['step_clear']:
                        audit['blocked_steps'].append(row['t'])
                a=row['action']
                collided=bool(agent.act(a)) if a in (1,2,3) else apply(agent,a,tilt)
                # The camera-only tilt helper returns None. Keep that distinct from False.
                assert collided==row['collision'], (name,row['t'],collided,row['collision'])
                err=math.dist(rel(agent.get_state().position),row['position'])
                assert err<1e-4
                audit['max_xy_m']=max(audit['max_xy_m'],err)
                integrate(eng.get_sensor_observations())
                if collided:banned[route.cell(dest)]=1
            print(name,audit['floor_match'],audit['max_xy_m'],audit['blocked_steps'],flush=True)
            if args.body:
                print([(s['slot'],s['tsdf']['n'],s['raw']['n']) for s in audit['station_checks']],flush=True)
                body.close()
                body=None
    finally:
        body=None
        eng.close()
    with args.output.open('x') as fout:json.dump(results,fout,indent=2,allow_nan=False)

if __name__=='__main__':main()
