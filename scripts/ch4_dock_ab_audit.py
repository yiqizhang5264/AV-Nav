"""Post-terminal counterfactuals. No renderer or model; no evaluations modified."""
import sys, hashlib, json, os, math, argparse, time, gzip
from pathlib import Path
from types import SimpleNamespace as NS

def read(f):
    return json.loads(f.read_bytes())

def lines(f):
    return list(map(json.loads,f.read_bytes().splitlines()))

def check(v,msg):
    if not v:raise ValueError(msg)

def digest(v):
    return hashlib.sha256(v).hexdigest()

def sha(v):
    return digest(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pairdir',type=Path)
    ap.add_argument('uid')
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    pair=read(args.pairdir/'pairs.json')[args.uid]
    data={k:Path(pair['path_'+k])for k in 'AB'}
    check(pair['A']==1 and pair['B']==0 and pair['aligned_exit'],'not a matched regression')
    identity=read(data['A']/'identity.json')
    check(identity==read(data['B']/'identity.json'),'identity')
    ev={};pre={};actions={}
    for k,d in data.items():
        ev[k]=lines(d/'active/events.jsonl')
        pre[k]=lines(d/'prefix.jsonl')
        actions[k]=[i['action'] for i in pre[k]]
        rec=read(d/'executed.json')
        check(rec['uid']==args.uid and read(d/'birth.json')['control']=='live_from_reset' and
              rec['actions']==actions[k] and rec['executed_sha256']==digest(bytes(actions[k])),'wrong run')
    def firstdiff(key):
        return next((i for i,(a,b) in enumerate(zip(pre['A'],pre['B'])) if a[key]!=b[key]),None)
    fork=firstdiff('action')
    check(fork==pair['first_fork'] and fork>=pair['exit_t'][0] and firstdiff('pre')>fork,'mismatched prefix')
    def rows(arm,name):
        return [e for e in ev[arm] if e['event']==name]
    def equal_through(name,fields,end):
        def items(k):
            return [(e['t'],*[e.get(x) for x in fields])for e in rows(k,name) if e['t']<=end]
        return items('A')==items('B')
    check(equal_through('review',['result','verdict'],fork) and equal_through('semantic_request',['request_sha'],fork)
          and equal_through('obs',['boxes','xy','yaw','pitch'],fork),'mismatched decisions')
    [reject]=[r for r in rows('B','return_to_native')if r['reason']=='insufficient_stop_support']
    t=reject['t']
    [deny]=[e for e in rows('B','stand_check')if e['t']==t]
    check(deny['legacy']['valid'] and not deny['shared']['valid'],'wrong failure')
    stand=rows('A','stand_check')[-1]
    root=Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research')
    hist=read(root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
    sys.path[:]=[str(root/'checkout/beliefmapnav_failure_research/scripts'),
                 str(root/'named_review_20261207/scripts'),*filter(None,hist['paths'])]
    import numpy as np
    import habitat_sim as hs
    import habitat.tasks.nav.nav as nav
    import habitat.sims.habitat_simulator.habitat_simulator as sl
    import quaternion
    from habitat.core.embodied_task import Measurements
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from replay_full_opportunities import check_start,run_config
    row=next(x for x in geo.read_csv(root/'data/episode_master_index.csv')if x['episode_uid']==args.uid)
    run,flat,config=run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep,mesh,key,groups,ds=geo.episode_geometry(row,run)
    check(ds==identity['shard_sha256'] and sha(ep)==identity['episode_sha256'] and
          ep['start_position']==identity['start_position'] and ep['start_rotation']==identity['start_rotation'],'dataset')
    goals=geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key]
    check(sha([[str(g['object_id']),[v['agent_state']['position'] for v in g['view_points']]]for g in goals])==
          identity['goal_views_sha'],'goal drift')
    cfg=NS(distance_to=flat['habitat.task.measurements.distance_to_goal.distance_to'],
           success_distance=flat['habitat.task.measurements.success.success_distance'])
    check(cfg.distance_to=='VIEW_POINTS' and cfg.success_distance==.1 and
          run['forward_m']==.25 and run['turn_deg']==30 and not run['allow_sliding'],'protocol')
    simcfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    check(not simcfg.sim_cfg.create_renderer and not simcfg.agents[0].sensor_specifications,'renderer')
    engine=hs.Simulator(simcfg)
    agent=engine.get_agent(0)
    class ScoreSim:
        pathfinder=engine.pathfinder
        geodesic_distance=sl.HabitatSim.geodesic_distance
        def get_agent_state(self):return agent.get_state()
    sim=ScoreSim()
    x,y,z,w=ep['start_rotation']
    rot=quaternion.as_rotation_matrix(np.quaternion(w,x,y,z))
    def score(k,cmd,nt):
        check(max(check_start(engine,ep))<1e-5,'start pose')
        origin=agent.get_state().position.copy()
        episode=NS(goals=[NS(view_points=[NS(agent_state=NS(position=p.tolist()))for p in pts])
                          for _,_,pts in groups],_shortest_path_cache=None)
        metrics=Measurements([m(sim=sim,config=cfg)for m in (nav.DistanceToGoal,nav.Success,nav.SPL)])
        task=NS(measurements=metrics,add_perf_timing=lambda *a:None)
        stop=nav.StopAction(sim=sim,config=cfg)
        stop.reset(task)
        metrics.reset_measures(episode=episode,task=task)
        errors=[];trace=[];hits=[];path=0.
        for i,a in enumerate(cmd):
            before=agent.get_state().position.copy()
            gps=(before-origin)@rot
            if i<nt:errors.append(math.dist(gps,pre[k][i]['gps']))
            if i>=len(cmd)-4 or t-2<=i<=t+9 or i in (fork,pair['exit_t'][0],272,274):
                trace.append(dict(t=i,position=before.tolist(),action=a,pre_distance=metrics.get_metrics()['distance_to_goal']))
            if a==0:
                check(i==len(cmd)-1,'premature stop')
                stop.step(task=task)
            elif a in (1,2,3):
                if agent.act(a):hits.append(i)
            else: check(a in (4,5),'action')
            path+=float(np.linalg.norm(agent.get_state().position-before))
            metrics.update_measures(episode=episode,task=task,action=a)
        check(max(errors)<1e-3,'GPS error '+str(max(errors)))
        dist_by_instance={}
        pos=agent.get_state().position.copy()
        for j,oid,points in groups:
            q=hs.MultiGoalShortestPath()
            q.requested_ends=points
            q.requested_start=pos
            ok=engine.pathfinder.find_path(q)
            dist_by_instance[str(oid)]=float(q.geodesic_distance) if ok else None
        return dict(steps=len(cmd),max_gps_error=max(errors),actions_sha=digest(bytes(cmd)),
                    distance_by_instance=dist_by_instance,position=pos.tolist(),travel_m=path,
                    tail_collisions=[i for i in hits if i>=t],trace=trace,
                    metrics={k:float(v)for k,v in metrics.get_metrics().items()})
    try:
        result={}
        for k in 'AB':
            val=result[k]=score(k,actions[k],len(actions[k]))
            original=read(data[k]/'executed.json')['metrics']['metrics']
            check(all(abs(v-original[key])<1e-4 for key,v in val['metrics'].items()),'terminal '+str((val['metrics'],original['distance_to_goal'])))
        for tag,suffix in [('stop',[0]),('look_and_stop',[4,0]),('forward_and_stop',[1,0]),
                           ('level_forward_stop',[4,1,0]),('level_turn_forward_stop',[4,3,1,0])]:
            result[tag]=score('B',actions['B'][:t]+suffix,t+1)
    finally:
        engine.close()
    snap=np.load(data['A']/'active/stop_inputs.npz')
    cloud={}
    for name in ('historical','shared'):
        pts=snap[name][:,:2]
        ds2={k:float(np.linalg.norm(pts-pos['xy'],axis=1).min())for k,pos in [('A',stand),('B',deny)]}
        check(abs(ds2['A']-stand['legacy' if name=='historical'else name]['distance'])<1e-5,'saved cloud')
        cloud[name]=ds2
    info=dict(uid=args.uid,identity=identity,first_action_change=fork,first_observation_change=firstdiff('pre'),
              exit_t=pair['exit_t'],reject_t=t,pose_gap=math.dist(stand['xy'],deny['xy']),
              A_cloud_at_both_poses=cloud,focal=float(snap['f']),protocol=vars(cfg),results=result,
              habitat_sim=hs.__version__,metric_code_sha=digest(Path(nav.__file__).read_bytes()),
              sim_config=config,source=read(args.pairdir/'plan.json')['commit'])
    with args.out.open('x')as f:json.dump(info,f,indent=2,allow_nan=False)
    print('positions',info['pose_gap'],cloud,info['focal'])
    for key,r in result.items():print(key,r['steps'],r['max_gps_error'],r['metrics'],r['distance_by_instance'])

if __name__=='__main__':
    main()
