"""Offline RGB recovery only. The simulator labels are not supplied to a network."""
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def replay(runs, research, dest, semantic_id=None):
    episode = runs / 'ch4_full_s42_20261218_a/run03'
    uid = 'p53SfW6mjZe:42'
    ident = read(episode/'identity.json')
    hist = research/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    src = research/'checkout/beliefmapnav_failure_research/scripts'
    sys.path[:] = [str(src), *filter(None, read(hist)['paths'])]
    import numpy as np
    import habitat_sim as hs
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import run_config
    from PIL import Image
    row = next(r for r in geo.read_csv(research/'data/episode_master_index.csv') if r['episode_uid'] == uid)
    run, flat, _ = run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep, mesh, key, groups, ds = geo.episode_geometry(row, run)
    assert ds == ident['shard_sha256'] and ep['start_position'] == ident['start_position']
    assert ep['start_rotation'] == ident['start_rotation'] and ep['object_category'] == ident['category']
    views = np.concatenate([v for _, _, v in groups])
    pre = list(map(json.loads, (episode/'prefix.jsonl').read_bytes().splitlines()))
    actions = [v['action'] for v in pre]
    audit = read(episode.parent/'sem_run03_1.json')
    assert audit['uid'] == uid and len(actions) == audit['steps'] and actions[-1] == 0
    for p in [episode/'prefix.jsonl', episode/'active/events.jsonl']:
        assert geo.checksum(p) == audit['inputs'][str(p)]
    steps = {r['t'] for r in audit['rows']}
    specs, cam, tilt = sem.camera_and_actions(hs, flat)
    assert cam['hfov'] == 79 and tilt == {4:30, 5:-30}
    cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
    cfg.agents[0].sensor_specifications = specs
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = 0
    dest.mkdir(exist_ok=False)
    sim = hs.Simulator(hs.Configuration(cfg.sim_cfg, cfg.agents))
    try:
        labels = {}
        imgs, _, _, _, _ = sem.observe(hs, sim, ep, actions, steps, views, tilt, retain_labels=labels)
        ledger = {}
        for t in sorted(steps):
            rgb = np.ascontiguousarray(imgs[t][None])
            h = hashlib.sha256(str((rgb.dtype.str, rgb.shape)).encode()+rgb.tobytes()).hexdigest()
            if pre[t]['pre']['rgb'] != h:
                raise ValueError('RGB mismatch at step '+str(t))
            Image.fromarray(rgb[0]).save(dest/('%04d.png' % t))
            if semantic_id is not None:
                np.save(dest/('%04d_offline.npy' % t), labels[t] == semantic_id)
            ledger[t] = h
        print('Verified', len(ledger), 'RGB frames', flush=True)
    finally:
        sim.close()
    (dest/'manifest.json').write_text(json.dumps(dict(uid=uid, shard=ds, habitat=hs.__version__,
        events=geo.checksum(episode/'active/events.jsonl'), frames=ledger, sid=semantic_id), indent=2))


if __name__ == '__main__':
    replay(*map(Path, sys.argv[1:]))
