"""Retrospective Habitat audit. Never loaded by the trigger, planner or reviewer."""
import argparse, gzip, hashlib, json, os, subprocess, sys
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def save(p, x):
    with p.open('x') as f:
        json.dump(x, f, indent=1, allow_nan=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('base', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    w = args.root / 'experiments/aa_wave1_20261203_01'
    src = args.root / 'checkout/beliefmapnav_failure_research/scripts'
    sys.path[:] = [str(src), *filter(None, read(w/'arms/ep83_A0/historical_runtime.json')['paths'])]
    import cv2, habitat_sim as hs, numpy as np
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start, run_config
    from restore_native_sensor_snapshot import apply
    args.out.mkdir(exist_ok=False)
    ids = read(args.root/'named_review_20261207/semantic/ids.json')
    master = {r['episode_uid']:r for r in geo.read_csv(args.root/'data/episode_master_index.csv')}
    assert len(ids) == len(set(ids)) == 92
    with gzip.open(args.root/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        actions = {q['episode_uid']:[s['action'] for s in q['rows']]
                   for q in map(json.loads,f) if q['episode_uid'] in ids}
    save(args.out/'provenance.json',dict(commit=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip(), argv=sys.argv, habitat=hs.__version__,
        cuda=os.environ['CUDA_VISIBLE_DEVICES'], offline_only=True, helpers={
        str(p):geo.checksum(p) for p in [Path(__file__), *(src/(n+'.py') for n in
        ['probe_action_geometry','probe_habitat_motion','probe_semantic_windows',
         'replay_full_opportunities','restore_native_sensor_snapshot'])]}))
    for i, uid in enumerate(ids):
        name = '%03d' % i
        folder = args.base/'rescan'/name
        if not (folder/'scan.json').is_file():
            folder = args.base/('scan%d' % (i%2))/name
        universe = folder.parent/'event_universe.json'
        if universe.exists() and not read(universe)[uid]:
            assert not folder.exists()
            continue
        rec = read(folder/'scan.json')
        assert rec['uid'] == uid
        if rec['status'] == 'no_trigger':
            continue
        v = read(folder/'input.json')
        row, cmds = master[uid], actions[uid]
        assert uid == v['uid'] and rec['fork'] == v['fork']
        assert hashlib.sha256(bytes(cmds)).hexdigest() == v['action_hash']
        run, flat, _ = run_config(Path(row['provenance_path']).with_name('stderr.log'))
        ep, mesh, key, _, ds = geo.episode_geometry(row,run)
        assert ds == v['dataset_hash']
        goals = [g for g in geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key]
                 if g['view_points']]
        cfg,_ = motion.create_config(hs,row,ep,mesh,run,flat)
        specs,_,tilt = sem.camera_and_actions(hs,flat)
        cfg.agents[0].sensor_specifications = specs
        cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
        cfg.sim_cfg.gpu_device_id = 0
        eng = hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
        try:
            assert max(check_start(eng,ep)) < 1e-5
            agent = eng.get_agent(0)
            for a in cmds[:v['fork']]:
                apply(agent,a,tilt)
            obs = eng.get_sensor_observations()
            assert hashlib.sha256(obs['rgb'][:,:,:3].tobytes()).hexdigest() == v['rgb_sha256']
            for sensor in ('rgb','semantic'):
                c = agent.get_state().sensor_states[sensor]
                assert np.linalg.norm(c.position-v['camera_position']) < 1e-5
                assert min(np.linalg.norm(sign*np.array(sem.q_wxyz(c.rotation))-v['camera_wxyz'])
                           for sign in [-1,1]) < 1e-5
            table = sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh','.semantic.txt')))
            mapping = sem.goal_mapping(eng.semantic_scene,table,goals,row['target_category'])
            goalids = [g['semantic_id'] for g in mapping['goals']]
            path = folder/'perception/mask.png'
            assert geo.checksum(path) == v['mask_sha256']
            mask = cv2.imread(str(path),0)>0
            depth = np.load(folder/'views/current.npz')['depth']
            assert hashlib.sha256(depth.tobytes()).hexdigest() == v['depth_sha256']
            valid = mask & (depth>=.5) & (depth<5) & np.isfinite(depth)
            s = obs['semantic'].reshape(mask.shape)
            target = np.isin(s,goalids)
            x,y,r,b = map(int,v['box_xyxy'])
            hist = sem.label_histogram(s[valid].reshape(-1,1),(int(valid.sum()),1))
            dominant = max(hist,key=hist.get) if hist else None
            best = max(goalids,key=lambda k: hist.get(k,0))
            item = dict(uid=uid, index=i, t=v['fork'], rgb=v['rgb_sha256'], mask_sha=v['mask_sha256'],
                        aligned=mapping['aligned'], mapping=mapping['goals'],
                        frame_px=int(target.sum()), box_px=int(target[y:b,x:r].sum()),
                        mask_px=int(mask.sum()),mask_hit=int(target[mask].sum()),
                        valid_px=int(valid.sum()), valid_hit=int(target[valid].sum()),
                        best_goal=best, best_hit=int(hist.get(best,0)),
                        dominant=dominant, dominant_raw=table.get(dominant,{}).get('category'),
                        dominant_px=int(hist.get(dominant,0)), histogram=hist)
            assert item['valid_px'] >= 24
            save(args.out/(name+'.json'),item)
            print(i,uid,item['aligned'],item['valid_hit'],item['valid_px'],item['dominant_raw'],flush=True)
        finally:
            eng.close()


if __name__ == '__main__':
    main()
