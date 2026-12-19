"""Closed-loop branch harness. The controller sees RGB-D and relative odometry only."""
import json,os,sys,subprocess,math,hashlib
from pathlib import Path
import numpy as np


def load(f):
    return json.loads(f.read_bytes())


def save(f,d):
    with f.open('x') as out:
        json.dump(d,out,indent=1,allow_nan=False,default=lambda x:x.tolist())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(p):
    return sha(Path(p).read_bytes())


def check(ok,why):
    if not ok:raise ValueError(why)


def setup(root,ep,out):
    work=ep/'workspace'
    hist=root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    script=Path(__file__).resolve().parent
    sys.path[:]=[str(script),str(root/'checkout/beliefmapnav_failure_research/scripts'),
                 str(work),*filter(None,load(hist)['paths'])]
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    out.mkdir(exist_ok=False)
    save(out/'run.json',dict(commit=commit,cmd=sys.argv,env_input_sha=digest(hist),
         python=sys.executable,device=os.environ.get('CUDA_VISIBLE_DEVICES'),source_sha=digest(__file__)))
    save(out/'identity.json',load(ep/'identity.json'))
    wd=out/'workspace'
    (wd/'data').mkdir(parents=True)
    for key in ['data/scene_datasets','yolov7','config']:
        (wd/key).symlink_to((work/key).resolve(),target_is_directory=True)
    os.chdir(wd)


class Lab:
    def __init__(self,ep,out):
        import habitat,habitat_sim,quaternion
        from habitat.config.default import patch_config
        import habitat.tasks.nav.nav as nav
        from omegaconf import OmegaConf
        from ch4_axis90_sim import Replay
        self.out=out
        self.ident=ident=load(ep/'identity.json')
        self.records=list(map(json.loads,(ep/'prefix.jsonl').read_bytes().splitlines()))
        self.config_path=ep/'hydra/.hydra/config.yaml'
        cfg=OmegaConf.load(self.config_path)
        # Discard only plugin sensors/visualizers not required for a frozen prefix and docking.
        h=cfg.habitat
        for k in ('base_explorer','frontier_sensor'):
            del h.task.lab_sensors[k]
        for k in ('frontier_exploration_map','traveled_stairs'):
            del h.task.measurements[k]
        check(h.task.measurements.distance_to_goal.distance_to=='VIEW_POINTS' and
              h.task.measurements.success.success_distance==.1 and h.environment.max_episode_steps==500,'protocol')
        check(list(h.task.actions)==['stop','move_forward','turn_left','turn_right','look_up','look_down'],'action map')
        check(h.simulator.forward_step_size==.25 and h.simulator.turn_angle==30 and
              not h.simulator.habitat_sim_v0.allow_sliding,'motion')
        self.cfg=patch_config(cfg)
        dataset=habitat.make_dataset(id_dataset=h.dataset.type,config=h.dataset)
        shard=Path(h.dataset.data_path).parent/'content'/(ident['scene']+'.json.gz')
        check(digest(shard)==ident['shard_sha256'],'changed dataset')
        import gzip
        with gzip.open(shard) as f:
            raw=json.load(f)['episodes'][ident['row_index']]
        def canonical(x):
            return sha(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
        check(canonical(raw)==ident['episode_sha256'],'source episode')
        chosen=[e for e in dataset.episodes if e.object_category==ident['category']
                and e.episode_id==str(ident['row_index']) and e.scene_id.endswith(raw['scene_id'])
                and np.allclose(e.start_position,ident['start_position'],rtol=0,atol=1.e-7)
                and np.allclose(e.start_rotation,ident['start_rotation'],rtol=0,atol=1.e-7)]
        check(len(chosen)==1,'ambiguous episode '+str(len(chosen)))
        goals=[[str(g.object_id),[v.agent_state.position for v in g.view_points]] for g in chosen[0].goals]
        check(canonical(goals)==ident['goal_views_sha'],'goal views')
        dataset.episodes=chosen
        self.env=habitat.Env(config=cfg,dataset=dataset)
        self.env.seed(h.seed)
        self.obs=self.env.reset()
        self.start=self.metrics()
        self.actions=[]
        self.collisions=[]
        self.path=0.
        self.trace=(out/'motion.jsonl').open('x',buffering=1)
        self.agent=self.env.sim.get_agent(0)
        self.origin=self.agent.get_state().position.astype(float)
        x,y,z,w=chosen[0].start_rotation
        rot=quaternion.as_rotation_matrix(np.quaternion(w,x,y,z))
        self.sensor=Replay.__new__(Replay)
        self.sensor.agent=self.agent
        self.sensor.np=np
        self.sensor.rot=quaternion.as_rotation_matrix
        self.sensor.basis=np.column_stack((-rot[:,2],-rot[:,0],rot[:,1]))
        self.sensor.origin=self.origin
        self.sensor.engine=self.env.sim
        d=h.simulator.agents.main_agent.sim_sensors.depth_sensor
        self.sensor.lo,self.sensor.hi,self.sensor.height=d.min_depth,d.max_depth,d.position[1]
        save(out/'task.json',dict(identity=ident,episode_id=chosen[0].episode_id,scene=chosen[0].scene_id,
             seed=h.seed,task=h.task.type,metrics=OmegaConf.to_container(h.task.measurements),
             config_sha=digest(self.config_path),metric_sha=digest(nav.__file__),sim=habitat_sim.__version__,
             habitat=habitat.__file__,measurement_code=nav.__file__,start=self.start,
             sensor='ideal relative FLU as in review, verified against task GPS and compass',
             disabled=['base_explorer','frontier_sensor','frontier_exploration_map','traveled_stairs']))
        print('env ready',chosen[0].episode_id,self.obs.keys(),flush=True)

    def observe(self):
        rgb,frame,yaw,pitch=self.sensor.observe()
        check(np.array_equal(self.obs['rgb'],rgb),'task RGB')
        gps=self.obs['gps']
        check(math.dist([-gps[2],-gps[0]],frame[0][:2])<.001,'GPS discrepancy')
        check(abs((yaw-math.degrees(float(self.obs['compass'][0]))+180)%360-180)<.01,'compass discrepancy')
        depth=self.obs['depth'].reshape(480,640)
        check(np.allclose(frame[2],.5+depth*4.5,rtol=0,atol=.00001),'depth discrepancy')
        return rgb,frame,yaw,pitch

    def metrics(self):
        return {k:float(v) for k,v in self.env.get_metrics().items()}

    def execute(self,a,phase):
        check(not self.env.episode_over and type(a)==int and 0<=a<6,'invalid step')
        t=len(self.actions)
        before=self.agent.get_state().position.copy()
        self.obs=self.env.step(a)
        dist=float(np.linalg.norm(self.agent.get_state().position-before))
        hit=a==1 and bool(self.env.sim.previous_step_collided)
        if hit:self.collisions.append(t)
        self.path+=dist
        self.actions.append(a)
        self.trace.write(json.dumps(dict(t=t,action=a,phase=phase,step_m=dist,path_m=self.path,hit=hit,
                    after=self.metrics(),stopped=bool(self.env.task.is_stop_called),over=self.env.episode_over))+'\n')
        if a==0:check(self.env.task.is_stop_called and self.env.episode_over,'STOP failed')
        return hit

    def replay(self,n):
        for t,ref in enumerate(self.records[:n]):
            if t==0:self.observe()
            check(t==ref['t'],'noncontiguous')
            for k in ('rgb','depth','gps','compass'):
                v=self.obs[k][None]
                check(sha(str((v.dtype.str,v.shape)).encode()+v.tobytes())==ref['pre'][k],f'{k} at {t}')
            self.execute(ref['action'],'prefix')
        check(len(self.actions)==n,'short prefix')

    def report(self):
        return dict(metrics=self.metrics(),start=self.start,called_stop=bool(self.env.task.is_stop_called),
                    over=self.env.episode_over,steps=len(self.actions),path_m=self.path,
                    actions=self.actions,actions_sha=sha(bytes(self.actions)),collisions=self.collisions)

    def close(self):
        self.trace.close()
        self.env.close()


def golden(root,ep,out):
    setup(root,ep,out)
    env=Lab(ep,out)
    try:
        env.replay(len(env.records))
        summary=env.report()
        ref=load(ep/'outcome.json')['metrics']['metrics']
        check(all(abs(ref[k]-v)<1e-5 for k,v in summary['metrics'].items()),'old task metrics changed')
        save(out/'golden.json',summary)
        print('golden',summary['metrics'],summary['steps'],summary['path_m'])
    finally:
        env.close()


if __name__=='__main__':golden(*(Path(k).resolve() for k in sys.argv[1:]))
