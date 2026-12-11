"""Execute legal STOP inside Habitat-Lab at both fixed candidate sites and verify the unchanged historical route."""
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

import historical_explore_views as h
import source_views as v


RUNS=Path('/home/zyq/AV-Nav/runs')
NATIVE=RUNS/'ch4_live_20261211_a/canonical_reference01/row_0000/TEEsavR23oF_0_baseline/attempt_001/hydra/.hydra/config.yaml'
FRAMES=RUNS/'ch4_historical_frontier_arrival_cameras01'
CASES=RUNS/'ch4_historical_frontier_arrival_dino_handoff01/complete.json'
LOCK=RUNS/'ch4_view_gpu2.lock'


def sha(x):return hashlib.sha256(x).hexdigest()


def run(out):
    import habitat
    import omegaconf
    from habitat.datasets import make_dataset
    from habitat.config.default import patch_config
    reg=h.read(CASES);master=v.RESEARCH/'data/episode_master_index.csv'
    rows={r['episode_uid']:r for r in csv.DictReader(master.open(encoding='utf-8-sig'))}
    goals={(r['uid'],r['t']):r for r in h.read(FRAMES/'design.json')['cases']};out.mkdir(exist_ok=False)
    v.dump(out/'design.json',dict(cases_sha=h.sha(CASES),config_sha=h.sha(NATIVE),code=h.sha(Path(__file__)),
           protocol='For both recovered DINO proposals, select all sites regardless of truth. Run each historical action to natural termination in official Habitat-Lab. Then explicit STOP at the source or after the registered map turn or equal-cost original actions. Compare real task Success/SPL and range to the original terminal and to bound physical RGB cameras. Repeat full prefixes from reset. Only standard task sensors and distance/success/SPL measures are evaluated; no policy or privileged online inference.'))
    for event in reg['rows']:
        uid,t=event['uid'],event['t'];r=rows[uid];c=goals[uid,t];scene=uid.split(':')[0]
        pair=h.read(FRAMES/(uid.replace(':','_')+'_'+str(t))/'paired.json')
        valid=h.read(RUNS/'ch4_historical_longitudinal_20a'/uid.replace(':','_')/'trajectory.json')
        seq=[int(k) for _,k in valid['actions']]
        cfg=omegaconf.OmegaConf.load(NATIVE)
        cfg.habitat.environment.iterator_options.shuffle=False
        dsroot=Path(r['dataset_file']).parent.parent;cfg.habitat.dataset.data_path=str(dsroot/'val.json.gz');cfg.habitat.dataset.content_scenes=[scene]
        cfg.habitat.dataset.scenes_dir=str(Path(r['source_root'])/'data/scene_datasets')
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=2
        cfg.habitat.task.lab_sensors={k:x for k,x in cfg.habitat.task.lab_sensors.items() if k in ('gps_sensor','compass_sensor','objectgoal_sensor','heading_sensor')}
        cfg.habitat.task.measurements={k:x for k,x in cfg.habitat.task.measurements.items() if k in ('distance_to_goal','success','spl','soft_spl','distance_to_goal_reward')}
        edited=set(cfg.habitat.task.measurements)
        if not {'distance_to_goal','success','spl'}<=edited or cfg.habitat.task.measurements.success.success_distance!=.1:raise ValueError('Official success geometry differs')
        cfg=patch_config(cfg)
        dataset=make_dataset(cfg.habitat.dataset.type,config=cfg.habitat.dataset);ep=dataset.episodes[int(uid.split(':')[1])]
        with gzip.open(r['dataset_file'],'rt') as f:raw_ep=json.load(f)['episodes'][int(uid.split(':')[1])]
        if sha(json.dumps(raw_ep,sort_keys=True).encode())!=r['dataset_row_sha256'] or list(ep.start_position)!=raw_ep['start_position'] or list(ep.start_rotation)!=raw_ep['start_rotation'] or ep.object_category!=r['target_category'] or Path(ep.scene_id).name.split('.')[0]!=scene:raise ValueError('Historical source episode differs')
        dataset.episodes=[ep];norm={}
        commands={'unchanged':seq,'stop_at_source':seq[:t]+[0],'turn_then_stop':seq[:t]+c['turns']+[0],'route_then_stop':seq[:t+len(c['turns'])]+[0]}
        targets={'stop_at_source':pair['source']['rgb_sha'],'turn_then_stop':(pair['turned'] or [pair['source']])[-1]['rgb_sha'],'route_then_stop':(pair['route'] or [pair['source']])[-1]['rgb_sha']}
        for arm,actions in commands.items():
            done=False
            while not done:
                if LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(2)<6144:time.sleep(5);continue
                with LOCK.open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if LOCK.with_suffix('.priority').exists() or v.free_gpu_mib(2)<6144:continue
                    with habitat.Env(cfg,dataset=dataset) as env:
                        ob=env.reset();prefix_rgb=None;pre=None
                        for j,k in enumerate(actions):
                            if env.episode_over:raise ValueError('Early termination before registered action')
                            if j==t:
                                prefix_rgb=sha(np.asarray(ob['rgb'])[...,:3].copy().tobytes())
                                if prefix_rgb!=pair['source']['rgb_sha']:raise ValueError('Original first camera differs')
                            if j==len(actions)-1 and arm!='unchanged':
                                rgb_sha=sha(np.asarray(ob['rgb'])[...,:3].copy().tobytes())
                                if rgb_sha!=targets[arm]:raise ValueError('Counterfactual camera before STOP differs')
                                pre=float(env.get_metrics()['distance_to_goal'])
                            ob=env.step(k)
                        if not env.episode_over:raise ValueError('Endpoint is not an actual Habitat terminal')
                        mm=env.get_metrics();result={k:float(mm[k]) for k in ['distance_to_goal','success','spl','soft_spl']}
                        if arm=='unchanged':
                            expected=json.loads(r['metrics_json'])
                            if any(abs(result[k]-float(expected[k]))>.001 for k in result):raise ValueError('Natural historical endpoint metrics differ: '+str((result,expected)))
                        norm[arm]=dict(steps=len(actions),action_sha=sha(bytes(actions)),source_rgb=prefix_rgb,pre_stop_distance_m=pre,metrics=result)
                    done=True
                time.sleep(1)
        v.dump(out/(uid.replace(':','_')+'_'+str(t)+'.json'),dict(uid=uid,t=t,category=r['target_category'],actions=norm))
        print(uid,t,'all native terminals verified',flush=True)
    v.dump(out/'complete.json',dict(cases=len(reg['rows']),design_sha=h.sha(out/'design.json')))


if __name__=='__main__':
    out=Path(sys.argv[1]);d=v.RESEARCH/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    rt=h.read(d);sys.path[:]=[str(v.DEPLOY),*filter(None,rt['paths'])]
    os.chdir(v.DEPLOY);run(out)