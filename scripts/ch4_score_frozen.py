"""Evaluate frozen commands with the archived Habitat-Lab metrics, without a navigation policy."""
from pathlib import Path
import argparse, json, gzip, hashlib, sys, subprocess
from types import SimpleNamespace as NS


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['root','trip','dock','output']:
        ap.add_argument(k,type=Path)
    ap.add_argument('--oracle-fork-stop',action='store_true',
                    help='Additionally score an immediate STOP at the frozen fork. Offline oracle only.')
    args=ap.parse_args()
    load=lambda p:json.loads(p.read_bytes())
    trip=load(args.trip/'result.json')
    dock=load(args.dock/'result.json')
    assert dock['uid']==trip['uid'] and dock['termination']=='stop'
    def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert digest(args.trip/'trace.json')==dock['trace_sha256']
    trace=load(args.trip/'trace.json')
    hist=load(args.root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
    sys.path[:]=[str(args.root/'checkout/beliefmapnav_failure_research/scripts'),
                 str(args.root/'named_review_20261207/scripts'),*filter(None,hist['paths'])]
    import habitat_sim as hs
    import habitat.tasks.nav.nav as nav
    import habitat.sims.habitat_simulator.habitat_simulator as simlab
    from habitat.core.embodied_task import Measurements
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from replay_full_opportunities import check_start,run_config
    import numpy as np
    row=next(x for x in geo.read_csv(args.root/'data/episode_master_index.csv') if x['episode_uid']==trip['uid'])
    run,flat,config=run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep,mesh,key,groups,ds=geo.episode_geometry(row,run)
    assert ds==trip['dataset_sha256']==dock['dataset_sha256'] and config==trip['config']
    with gzip.open(args.root/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        original=next(x['rows'] for x in map(json.loads,f) if x['episode_uid']==trip['uid'])
    old=[q['action'] for q in original]
    assert hashlib.sha256(bytes(old)).hexdigest()==trip['actions_sha256']
    new=old[:trip['fork']]+[q['action'] for q in trace+dock['rows']]
    assert len(new)==dock['t_terminal']+1 and new[-1]==0 and 0 not in new[:-1]
    limit=flat['habitat.environment.max_episode_steps']
    assert len(new)<=limit and len(old)==limit
    cfg=NS(distance_to=flat['habitat.task.measurements.distance_to_goal.distance_to'],
           success_distance=flat['habitat.task.measurements.success.success_distance'])
    assert cfg.distance_to=='VIEW_POINTS' and cfg.success_distance==dock['threshold']
    simcfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    engine=hs.Simulator(simcfg)
    agent=engine.get_agent(0)
    class ScoreSim:
        pathfinder=engine.pathfinder
        geodesic_distance=simlab.HabitatSim.geodesic_distance
        def get_agent_state(self):return agent.get_state()
    sim=ScoreSim()
    def score(actions,paired):
        assert max(check_start(engine,ep))<1e-5
        goals=[NS(view_points=[NS(agent_state=NS(position=p.tolist())) for p in pts]) for _,_,pts in groups]
        episode=NS(goals=goals,_shortest_path_cache=None)
        metrics=Measurements([m(sim=sim,config=cfg) for m in (nav.DistanceToGoal,nav.Success,nav.SPL)])
        task=NS(measurements=metrics,add_perf_timing=lambda *a:None)
        stop=nav.StopAction(sim=sim,config=cfg)
        stop.reset(task)
        metrics.reset_measures(episode=episode,task=task)
        initial=metrics.get_metrics()['distance_to_goal']
        path=0.
        tail=[]
        errors=[]
        collisions=[]
        for t,a in enumerate(actions):
            before=agent.get_state().position.copy()
            if paired and t>=dock['handoff_t']:
                cmd=dock['rows'][t-dock['handoff_t']]
                assert t==cmd['t']
                errors.append(float(np.linalg.norm(before-np.array(cmd['position']))))
            if a==0:
                assert t==len(actions)-1
                stop.step(task=task)
            elif a in (1,2,3):
                if agent.act(a):collisions.append(t)
            else:
                assert a in (4,5)  # No camera renderer; tilt has no base motion.
            path+=float(np.linalg.norm(agent.get_state().position-before))
            metrics.update_measures(episode=episode,task=task,action=a)
            if t>=len(actions)-6 or t==trip['fork']:
                tail.append(dict(t=t,action=a,**metrics.get_metrics()))
        return dict(actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(),actions=len(actions),
                    init_distance=initial,called_stop=task.is_stop_called,path_m=path,collisions=collisions,
                    pose_error_m=max(errors) if errors else None,metrics=dict(metrics.get_metrics()),post_action=tail)
    try:
        baseline=score(old,False)
        variant=score(new,True)
        if args.oracle_fork_stop:
            oracle=score(old[:trip['fork']]+[0],False)
    finally:
        engine.close()
    check=dict(baseline_success=baseline['metrics']['success']==float(row['success']),
               same_poses=variant['pose_error_m']<1e-5,
               path=abs(variant['path_m']-dock['full_path_m'])<1e-4,
               success=variant['metrics']['success']==float(dock['conditional_success']),
               distance=abs(variant['metrics']['distance_to_goal']-dock['terminal_legal_distance'])<1e-5,
               spl=abs(variant['metrics']['spl']-dock['conditional_spl'])<1e-5)
    result=dict(uid=trip['uid'],dataset_sha256=ds,config=config,measurement_config=vars(cfg),
         episode_limit=limit,sim=hs.__version__,nav_source=nav.__file__,nav_sha256=digest(nav.__file__),
         simulator_sha256=digest(simlab.__file__),git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         cmd=sys.argv,baseline=baseline,variant=variant,checks=check,source=digest(__file__),
         scope='Offline motion replay. Native Habitat-Lab StopAction, geodesic distance, DistanceToGoal, Success, SPL. Tilt has no base motion. No model inference.')
    if args.oracle_fork_stop:
        result['oracle_stop_at_fork']=oracle
        print('Diagnostic premature STOP',oracle['metrics'])
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'result.json').open('x') as f:
        json.dump(result,f,indent=2,default=lambda x:x.item(),allow_nan=False)
    print(baseline['metrics'],variant['metrics'],check)
    assert all(check.values())

if __name__=='__main__':
    main()
