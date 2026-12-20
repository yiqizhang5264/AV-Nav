"""Check changed historical endpoints and screen ALL readable frontiers at one decision.
Exploration runs end at a local waypoint or intervention horizon, not a navigation SR trial.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
import json, gzip, hashlib, subprocess, os, csv
from ch4_terminal_sensitivity import read, save, sensor_hash


def flips(a):
    import habitat
    import numpy as np
    from omegaconf import OmegaConf
    src = a.root/'diagnostics/module_events_02'
    meta = {r["episode_uid"]:r for r in csv.DictReader(open(a.root/"data/episode_master_index.csv"))}
    todo = {x["uid"]:x for x in csv.DictReader(open(a.flips)) if x["old"]!=x["new"]}
    with gzip.open(src/"timeline.jsonl.gz") as f:
        raw = {x["episode_uid"]:[r["action"] for r in x["rows"]] for x in map(json.loads,f) if x["episode_uid"] in todo}
    for uid in sorted(todo):
        x=todo[uid]
        r=meta[uid]
        cfg=OmegaConf.load(a.run/'hydra/.hydra/config.yaml')
        h=cfg.habitat
        h.simulator.agents_order=list(h.simulator.agents)
        h.dataset.scenes_dir=str((a.run/'workspace'/h.dataset.scenes_dir).resolve())
        h.dataset.data_path=str(Path(r['dataset_file']).parents[1]/'val.json.gz')
        h.dataset.content_scenes=[r["scene_id"]]
        for key in ('frontier_exploration_map','traveled_stairs'):
            del h.task.measurements[key]
        for key in ('base_explorer','frontier_sensor'):
            del h.task.lab_sensors[key]
        assert h.task.measurements.distance_to_goal.distance_to=="VIEW_POINTS" and h.task.measurements.success.success_distance==.1
        dataset=habitat.make_dataset(h.dataset.type,config=h.dataset)
        ep=dataset.episodes[int(r["episode_id"])]
        assert ep.object_category==r["target_category"] and r["scene_id"] in ep.scene_id
        assert np.allclose(ep.start_position,json.loads(r['start_position_json']))
        assert np.allclose(ep.start_rotation,json.loads(r['start_rotation_json']))
        dataset.episodes=[ep]
        res={}
        with habitat.Env(config=cfg,dataset=dataset) as env:
            for name,cmds in (("old",raw[uid]),("new",raw[uid][:int(x["t"])]+[0])):
                env.reset()
                for act in cmds:
                    assert not env.episode_over
                    env.step(act)
                assert env.episode_over
                result={k:float(z) for k,z in env.get_metrics().items()}
                res[name]=dict(actions=len(cmds),metrics=result)
                print(uid,name,result,flush=True)
                assert result['success']==float(x[name])
                if name=='old':
                    m=json.loads(r['metrics_json'])
                    for k in ('success','spl','distance_to_goal'):
                        assert abs(result[k]-m[k])<1e-4
                else:
                    assert abs(result['distance_to_goal']-float(x['d_view']))<1e-4
        save(a.dst/(uid.replace(':','_')+'.json'),dict(uid=uid,crossing=x,results=res))


def probe(a):
    import numpy as np
    import torch
    import cv2
    import habitat_sim as hs
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff,quaternion_rotate_vector
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from restore_native_sensor_snapshot import apply
    from replay_full_opportunities import check_start,run_config
    from replay_blacklist_pointnav import original_method,PINNED,WEIGHT
    from panel_checks import circles
    from room_frontiers import nearby_room, red_rings
    cv2.setNumThreads(1)
    uid=read(a.run/'outcome.json')['identity']
    i=a.at
    def panels(t):
        im=cv2.imread(str(a.run/'merge_images/1'/f'{t}.jpg'))
        assert im.shape[:2]==(1000,7733)
        A,B,M=im[:,2333:3333],im[:,3383:4383],im[:,-1200:-200]
        p,sa=circles(A)
        q,sb=circles(B)
        assert min(sa,sb)>=.85 and np.linalg.norm(np.subtract(p,q))<=1.5
        other=red_rings(B)
        centers=[c for c in red_rings(A) if any(np.linalg.norm(np.subtract(c,d))<=1.5 for d in other)]
        return [dict(key=j,xy=((500-np.asarray(c)[::-1]-.5)/20).tolist(),colour=nearby_room(M,c))
                for j,c in enumerate([p]+centers)]
    goals=panels(i)
    prior=np.array(panels(i-1)[0]['xy'])
    if a.primary:
        assert np.linalg.norm(np.asarray(a.primary)-goals[0]["xy"])<.05
        goals[0]['xy']=a.primary
    trace=list(map(json.loads,open(a.run/'prefix.jsonl')))
    obs={d["t"]:d for d in map(json.loads,open(a.run/'active/events.jsonl')) if d["event"]=="obs"}
    dep=a.run/'workspace'
    for fn,digest in PINNED.items():assert geo.checksum(dep/fn)==digest
    act=original_method(dep,torch,np)
    row=next(r for r in geo.read_csv(a.root/'data/episode_master_index.csv') if r['episode_uid']==uid)
    run,flat,_=run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep,mesh,key,groups,ds=geo.episode_geometry(row,run)
    assert ds==read(a.run/'identity.json')['shard_sha256']
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    specs,cam,tilt=sem.camera_and_actions(hs,flat)
    dp='habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.'
    props={k[len(dp):]:v for k,v in flat.items() if k.startswith(dp)}
    depth=hs.CameraSensorSpec()
    depth.uuid,depth.sensor_type,depth.sensor_subtype='depth',hs.SensorType.DEPTH,hs.SensorSubType.PINHOLE
    depth.resolution,depth.position,depth.orientation,depth.hfov=[props['height'],props['width']],props['position'],props['orientation'],props['hfov']
    cfg.agents[0].sensor_specifications=specs+[depth]
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0
    sensor=SimpleNamespace(uuid='depth',min_depth_value=props['min_depth'],max_depth_value=props['max_depth'],normalize_depth=props['normalize_depth'])
    policy='habitat_baselines.rl.policy.'
    weights=dep/flat[policy+'pointnav_policy_path']
    assert geo.checksum(weights)==WEIGHT
    model=WrappedPointNavResNetPolicy(str(weights))
    state=SimpleNamespace(_pointnav_policy=model,_depth_image_shape=tuple(flat[policy+'depth_image_shape']),
                          _pointnav_stop_radius=flat[policy+'pointnav_stop_radius'],_policy_info={},
                          _stop_action=torch.tensor([[0]],device='cuda'))
    sim=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    ag=sim.get_agent(0)
    q0=quaternion_from_coeff(ep['start_rotation'])
    try:
        legal=[g for g in geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key] if g['view_points']]
        table=sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh','.semantic.txt')))
        mapping=sem.goal_mapping(sim.semantic_scene,table,legal,row['target_category'])
        assert mapping['aligned']
        ids=[g['semantic_id'] for g in mapping['goals']]
        distance=geo.distance_query(hs,sim.pathfinder,np.concatenate([g[2]for g in groups]))
        save(a.dst/'probe.json',dict(uid=uid,t=i,anchors=goals,prior=prior.tolist(),weights=WEIGHT,
                  ids=ids,source=str(a.run),dataset=ds,pointnav=PINNED,limit=a.limit))
        for target in goals:
            goal=np.array(target['xy'])
            # Use an identical fresh recurrent state in every arm, including the selected point.
            # Panel quantization alone cannot tell whether the root originally reset PointNav.
            model.reset()
            state._last_goal=np.array([np.inf,np.inf])
            assert max(check_start(sim,ep))<1e-5
            for f in trace[:i]:apply(ag,f['action'],tilt)
            rows=[]
            for t in range(i,i+a.limit+1):
                s=sim.get_sensor_observations()
                pose=ag.get_state()
                local=quaternion_rotate_vector(q0.inverse(),pose.position-np.asarray(ep['start_position'],dtype=np.float32))
                xy=np.array([-local[2],-local[0]],dtype=np.float32)
                heading=float(HeadingSensor._quat_to_xy_heading(None,pose.rotation.inverse()*q0)[0])
                rho=float(np.linalg.norm(goal-xy))
                pix={sid:int((s['semantic']==sid).sum()) for sid in ids}
                rgb=sensor_hash(s['rgb'][:,:,:3].copy())
                if t==i:
                    assert rgb==trace[t]['pre']['rgb'] and np.linalg.norm(xy-obs[i]['xy'])<1e-4
                out=dict(t=t,xy=xy.tolist(),xyz=pose.position.tolist(),rho=rho,matching=rgb==trace[t]['pre']['rgb'],
                         d_view=distance(pose.position),px=pix)
                rows.append(out)
                if rho<=.5 or t>=i+a.limit:break
                d=HabitatSimDepthSensor.get_observation(sensor,{'depth':s['depth']})
                state._num_steps=t
                state._observations_cache=dict(robot_xy=xy,robot_heading=heading,nav_depth=torch.from_numpy(d[None]).cuda())
                with torch.inference_mode():
                    cmd=int(act(state,goal,stop=False).item())
                out.update(action=cmd)
                if cmd==0:break
                hit=ag.act(cmd)
                out.update(hit=bool(hit),move=float(np.linalg.norm(ag.get_state().position-pose.position)))
            stats=dict(steps=len(rows)-1,arrived=rows[-1]['rho']<=.5,final=rows[-1]['rho'],
                       collisions=sum(x.get('hit',False) and x.get('action')==1 for x in rows),
                       path=sum(x.get('move',0) for x in rows),peak=max(sum(x['px'].values())for x in rows),
                       matched=next((k for k,r in enumerate(rows) if not r['matching']),len(rows)))
            save(a.dst/f"branch_{target['key']}.json",dict(target=target,stats=stats,rows=rows))
            print(target,stats,flush=True)
    finally:
        sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','run','dst'):p.add_argument(key,type=Path)
    p.add_argument('--flips',type=Path)
    p.add_argument('--at',type=int)
    p.add_argument('--primary',nargs=2,type=float)
    p.add_argument('--limit',type=int,default=60)
    a=p.parse_args()
    a.dst.mkdir(parents=True)
    save(a.dst/'meta.json',dict(argv=sys.argv,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    runtime=read(a.root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
    sys.path[:]=[str(a.run/'workspace'),str(a.root/'checkout/beliefmapnav_failure_research/scripts'),
                 str(a.root/'named_review_20261207/scripts'),*filter(None,runtime['paths'])]
    if a.flips:flips(a)
    else:probe(a)

