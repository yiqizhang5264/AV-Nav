"""Measure world-space revisits at the observed map switches, independent of map rendering."""
import argparse
import csv
import json
from pathlib import Path
import sys

import habitat_sim as hs
import numpy as np


def run(root):
    sys.path.insert(0, str(root/'scripts'))
    import probe_action_geometry as geometry
    import probe_habitat_motion as motion
    from replay_full_opportunities import run_config

    with (root/'data/episode_master_index.csv').open() as stream:
        row, = [r for r in csv.DictReader(stream) if r['episode_uid']=='qyAac8rV8Zk:90']
    actions=geometry.read_actions(row)
    run, flat, provenance=run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep,mesh,_,groups,hash_=geometry.episode_geometry(row,run)
    cfg,_=motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.load_semantic_mesh=True
    assert not cfg.sim_cfg.create_renderer and not cfg.agents[0].sensor_specifications
    with hs.Simulator(cfg) as engine:
        poses=motion.run_motion(engine,ep,actions)
        query=geometry.distance_query(hs,engine.pathfinder,np.concatenate([g[2] for g in groups]))
        terminal_error=abs(query(poses[-1])-json.loads(row['metrics_json'])['distance_to_goal'])
        levels,regions=len(engine.semantic_scene.levels),len(engine.semantic_scene.regions)
    assert terminal_error<.005
    earlier=poses[:169]
    events=[]
    for t in (202,240,293,330,499):
        distances=np.linalg.norm(earlier-poses[t],axis=1)
        u=int(np.argmin(distances))
        events.append(dict(t=t,xyz=poses[t].tolist(),nearest_earlier_t=u,earlier_xyz=poses[u].tolist(),
                           euclidean_m=float(distances[u]),delta_y_to_start_m=float(poses[t,1]-poses[0,1])))
    return dict(uid=row['episode_uid'],comparison_range=[0,168],sem_levels=levels,sem_regions=regions,
                dataset_sha256=hash_,config=provenance,terminal_error=terminal_error,events=events)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    args=p.parse_args();result=run(args.root.resolve())
    with args.out.open('x') as stream:json.dump(result,stream,indent=2)
