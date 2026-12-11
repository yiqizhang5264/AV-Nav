"""Replay an exact historical fork inside official Habitat-Lab using a bounded frozen local waypoint."""
import csv
import fcntl
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import frontier_dino_oracle_stop as oracle
import frontier_numeric_title as numeric
import historical_explore_views as historical
import source_views as views


def save(path, value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)


def main(out):
    import habitat
    import cv2
    from habitat.datasets import make_dataset
    from habitat.config.default import patch_config
    from omegaconf import OmegaConf
    from vlfm.utils.geometry_utils import rho_theta
    root=oracle.RUNS
    uid='XB4GS9ShBRE:19';t=415
    original=historical.read(root/'ch4_historical_frontier_arrival_oracle_stop02/XB4GS9ShBRE_19_149.json')['actions']['unchanged']
    ref=next(x for x in historical.read(root/'ch4_20261211_split/history20_blind_v1/manifest.json')['entries'] if x['uid']==uid)
    frames={f['t']:f for f in historical.read(root/'ch4_historical_stair_competition_case01/complete.json')['frames']}
    trajectory=historical.read(root/'ch4_historical_longitudinal_20a/XB4GS9ShBRE_19/trajectory.json')
    commands=[int(a) for _,a in trajectory['actions']]
    with (views.RESEARCH/'data/episode_master_index.csv').open(encoding='utf-8-sig') as f:
        row=next(r for r in csv.DictReader(f) if r['episode_uid']==uid)
    if oracle.sha(bytes(commands))!=original['action_sha']:raise ValueError('Original route changed')
    with gzip.open(views.RESEARCH/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        timeline=next(x['rows'] for x in map(json.loads,f) if x['episode_uid']==uid)
    def event(k,n):return next(e['value'] for e in timeline[k]['events'] if e['event']==n)
    prior=event(t-1,'goal_xy_m');theta=event(t-1,'origin_theta_rad');current=event(t,'existing_cloud_distance_xy_m')
    out.mkdir(exist_ok=False)
    save(out/'design.json',dict(uid=uid,t=t,config=historical.sha(oracle.NATIVE),script=historical.sha(Path(__file__)),
         previous_unchanged=original,thresholds=dict(proximity_m=1.,stop_m=.6,stalled_m=.1,max_fork_actions=6),
         protocol='Independent branch after identical action prefixes. Crosscheck historical JPEG rounded waypoint against printed native range and bearing before the fork plus current printed existing-cloud range. Require real camera hash each of t410 through t415; if constraints fail censor the frozen-waypoint arm. Oracle unconditional STOP at t415 is evaluated separately. Otherwise follow deployed <1m branch only using GPS and fixed pre-fork online goal; retain original previous-distance memory. Halt as indeterminate if thresholds ambiguous under image rounding or local domain exceeded. No future detection, depth, or privileged target enters these actions. Full policy may update waypoint and take other decisions.'))
    xy=[]
    for step in (t-2,t-1,t):
        p=Path(ref['image_dir'])/f'{step}.jpg'
        if historical.sha(p)!=frames[step]['frame']['jpeg_sha']:raise ValueError('Original frame changed')
        d=numeric.read_title(cv2.imread(str(p)))
        if d['status']!='numeric':raise ValueError('Source XY missing')
        xy.append(d['xy'])
    if xy[1]!=xy[0] or xy[1]!=xy[2]:raise ValueError('Unstable native waypoint title')
    goal=np.array(xy[1]);cfg=OmegaConf.load(oracle.NATIVE)
    cfg.habitat.environment.iterator_options.shuffle=False
    cfg.habitat.dataset.data_path=str(Path(row['dataset_file']).parent.parent/'val.json.gz')
    cfg.habitat.dataset.content_scenes=[uid.split(':')[0]]
    cfg.habitat.dataset.scenes_dir=str(Path(row['source_root'])/'data/scene_datasets')
    cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=2
    cfg.habitat.task.lab_sensors={k:x for k,x in cfg.habitat.task.lab_sensors.items() if k in ('gps_sensor','compass_sensor','objectgoal_sensor','heading_sensor')}
    cfg.habitat.task.measurements={k:x for k,x in cfg.habitat.task.measurements.items() if k in ('distance_to_goal','success','spl','soft_spl','distance_to_goal_reward')}
    if cfg.habitat.task.measurements.success.success_distance!=.1:raise ValueError('Wrong evaluation radius')
    cfg=patch_config(cfg)
    dataset=make_dataset(cfg.habitat.dataset.type,config=cfg.habitat.dataset);i=int(uid.split(':')[1]);ep=dataset.episodes[i]
    with gzip.open(row['dataset_file'],'rt') as f:raw=json.load(f)['episodes'][i]
    if (oracle.sha(json.dumps(raw,sort_keys=True).encode())!=row['dataset_row_sha256'] or list(ep.start_position)!=raw['start_position']
            or list(ep.start_rotation)!=raw['start_rotation'] or ep.object_category!=row['target_category'] or Path(ep.scene_id).name.split('.')[0]!=uid.split(':')[0]):raise ValueError('Incorrect original source')
    dataset.episodes=[ep]
    for arm in ('oracle_stop','frozen_waypoint_native_near'):
        done=False
        while not done:
            if oracle.LOCK.with_suffix('.priority').exists() or views.free_gpu_mib(2)<6144:time.sleep(5);continue
            with oracle.LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if oracle.LOCK.with_suffix('.priority').exists() or views.free_gpu_mib(2)<6144:continue
                with habitat.Env(cfg,dataset=dataset) as env:
                    ob=env.reset();trace=[];checks={};reason=None
                    for j in range(t+1):
                        if 410<=j and oracle.sha(np.asarray(ob['rgb'])[...,:3].copy().tobytes())!=frames[j]['frame']['rgb_sha']:raise ValueError('Source camera differs')
                        if j in (t-1,t):
                            y,_,x=ob['gps'];distance,bearing=rho_theta(np.array([-x,-y]),float(ob['compass'][0]),goal)
                            checks[j]=dict(distance=float(distance),angle=float(bearing),logged_distance=prior if j==t-1 else current)
                            if abs(distance-checks[j]['logged_distance'])>8e-5 or (j==t-1 and abs((bearing-theta+np.pi)%(2*np.pi)-np.pi)>.0002):reason='waypoint_range_or_bearing_unbound'
                        if j<t:ob=env.step(commands[j])
                    prev=prior
                    for j in range(6):
                        y,_,x=ob['gps'];d=float(np.linalg.norm(goal-np.array([-x,-y])))
                        st=dict(relative_step=j,online_distance_m=d,previous_online_distance_m=prev,
                                official_distance_m=float(env.get_metrics()['distance_to_goal']))
                        if arm=='oracle_stop':act=0
                        elif reason:break
                        elif min(abs(d-1),abs(d-.6),abs(abs(d-prev)-.1))<.00015 or d>=1:
                            reason='outside_near_rule_or_precision_bound';break
                        else:act=0 if d<=.6 or abs(d-prev)<.1 else 1
                        st['action']=act;trace.append(st);ob=env.step(act);prev=d
                        if env.episode_over:break
                    result={k:float(env.get_metrics()[k]) for k in ('distance_to_goal','success','spl','soft_spl')} if env.episode_over else None
                    save(out/(arm+'.json'),dict(uid=uid,t=t,goal=xy,source_checks=checks,source_binding_issue=reason,
                         source_action_sha=oracle.sha(bytes(commands[:t])),trace=trace,actual_terminal=bool(env.episode_over),
                         reason=reason if not env.episode_over else None,metrics=result))
                done=True
    save(out/'complete.json',dict(arms=2,original=original))


if __name__=='__main__':
    out=Path(sys.argv[1]);rt=historical.read(views.RESEARCH/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json')
    sys.path[:]=[str(views.DEPLOY),*filter(None,rt['paths'])];os.chdir(views.DEPLOY);main(out)
