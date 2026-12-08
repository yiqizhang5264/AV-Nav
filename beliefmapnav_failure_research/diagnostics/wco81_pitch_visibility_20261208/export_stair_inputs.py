"""Recover RGB, depth and aligned HM3D instance IDs at the stair decision."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import habitat_sim as hs
import numpy as np


def collect(root, steps, out):
    sys.path.insert(0,str(root/'scripts'))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start,run_config
    from restore_native_sensor_snapshot import apply

    rows=list(map(json.loads,steps.read_text().splitlines()))
    idx,=[r for r in geo.read_csv(root/'data/episode_master_index.csv') if r['episode_uid']=='wcojb4TFT35:81']
    run,flat,cfg_record=run_config(Path(idx['provenance_path']).with_name('stderr.log'))
    ep,mesh,_,_,_=geo.episode_geometry(idx,run)
    specs,rgb_cfg,tilt=sem.camera_and_actions(hs,flat)
    prefix='habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.'
    dep={k[len(prefix):]:v for k,v in flat.items() if k.startswith(prefix)}
    for k in ('position','orientation','hfov','width','height','noise_model','sensor_subtype'):
        assert rgb_cfg[k]==dep[k]
    depth=hs.CameraSensorSpec();depth.uuid='depth';depth.sensor_type=hs.SensorType.DEPTH
    depth.sensor_subtype=hs.SensorSubType.PINHOLE;depth.resolution=[dep['height'],dep['width']]
    depth.position,depth.orientation,depth.hfov=dep['position'],dep['orientation'],dep['hfov']
    cfg,_=motion.create_config(hs,idx,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer=cfg.sim_cfg.requires_textures=cfg.sim_cfg.load_semantic_mesh=True
    cfg.sim_cfg.gpu_device_id=0;cfg.agents[0].sensor_specifications=specs+[depth]
    out.mkdir(exist_ok=False,parents=True)
    sim=hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    try:
        assert max(check_start(sim,ep))<1e-5
        agent=sim.get_agent(0)
        for r in rows:
            t=r['t']
            if t in (244,245):
                obs=sim.get_sensor_observations();rgb=np.ascontiguousarray(obs['rgb'][:,:,:3]);z=obs['depth']
                sha=hashlib.sha256(rgb.tobytes()).hexdigest();assert sha==r['original_rgb_sha'] and z.dtype==np.float32
                normalized=(np.clip(z,dep['min_depth'],dep['max_depth'])-dep['min_depth'])/(dep['max_depth']-dep['min_depth'])
                assert normalized.dtype==np.float32 and dep['normalize_depth']
                s=agent.get_state().sensor_states
                for k in ('semantic','depth'):
                    assert np.allclose(s[k].position,s['rgb'].position,rtol=0,atol=1e-6)
                    assert abs(abs(np.dot(sem.q_wxyz(s[k].rotation),sem.q_wxyz(s['rgb'].rotation)))-1)<1e-6
                np.savez_compressed(out/f't{t}.npz',rgb=rgb,depth_m=z,depth_normalized=normalized[:,:,None],semantic=obs['semantic'])
            if t>=245:break
            apply(agent,r['action'],tilt)
    finally:sim.close()
    annotation=mesh.with_name(mesh.name.replace('.basis.navmesh','.semantic.txt'))
    (out/'metadata.json').write_text(json.dumps(dict(sensor=dep,source=cfg_record,semantic_path=str(annotation),
           class_by_instance=sem.semantic_table(annotation),trajectory=str(steps)),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','steps','out'):parser.add_argument(name,type=Path)
    a=parser.parse_args();collect(a.root,a.steps,a.out)
