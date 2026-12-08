"""Compare 15 and 30 degree sensor rotations against the archived RGB three times."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import habitat_sim as hs
import magnum as mn
import numpy as np


def audit(root, steps, out):
    sys.path.insert(0, str(root/'scripts'))
    import probe_semantic_windows as sem
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from replay_full_opportunities import run_config, check_start
    from restore_native_sensor_snapshot import apply

    uid='wcojb4TFT35:81'
    row, = [x for x in geo.read_csv(root/'data/episode_master_index.csv') if x['episode_uid']==uid]
    run, flat, cfg_ref = run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep, mesh, _, _, _ = geo.episode_geometry(row, run)
    specs,camera,tilt = sem.camera_and_actions(hs,flat)
    cfg,_ = motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=True
    cfg.sim_cfg.gpu_device_id=0
    cfg.agents[0].sensor_specifications=[specs[0]]
    sim=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    results=[]
    try:
        assert max(check_start(sim,ep))<1e-5
        agent=sim.get_agent(0); node=agent._sensors['rgb'].node
        for item in map(json.loads,steps.read_text().splitlines()):
            t=item['t']
            if t in (29,36,37,245,246,273,499):
                current=node.rotation
                quat=list(current.vector)+[float(current.scalar)]
                angle=float(np.degrees(2*np.arctan2(quat[0],quat[3])))
                assert abs(angle-item['pitch_deg'])<1e-4
                ref,_,valid,info=sem.archived_panel(cv2,Path(row['image_dir'])/f'{t}.jpg',camera)
                errors={}
                for magnitude in ((0,15,30) if item['pitch_deg'] else (0,)):
                    trial=magnitude*np.sign(item['pitch_deg'])
                    node.rotation=mn.Quaternion.rotation(mn.Deg(float(trial)),mn.Vector3.x_axis())
                    rgb=sim.get_sensor_observations()['rgb'][:,:,:3]
                    thumb=cv2.resize(cv2.resize(rgb,tuple(info['source_panel_size'])),sem.COMPARE_SIZE,interpolation=cv2.INTER_AREA)
                    errors[str(int(trial))]=sem.errors(ref,thumb,valid)
                node.rotation=current
                results.append(dict(t=t,camera_local_xyzw=quat,measured_camera_pitch_deg=angle,photo_errors=errors))
            apply(agent,item['action'],tilt)
    finally:
        sim.close()
    with out.open('x') as stream:json.dump(dict(uid=uid,steps=results,run_config=cfg_ref),stream,indent=2)
    print([(x['t'],x['measured_camera_pitch_deg'],{k:v['mae'] for k,v in x['photo_errors'].items()}) for x in results])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','steps','out'):p.add_argument(key,type=Path)
    args=p.parse_args();audit(args.root,args.steps,args.out)
