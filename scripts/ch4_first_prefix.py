"""Reconstruct pre-action depth through the first mobile review trigger. No policy or oracle output."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def digest(a):
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


def axes(yaw, pitch):
    # Columns are the right/down/optical axes of the RGB-D camera, in episode FLU.
    y, p = map(math.radians, (yaw, pitch))
    c, s = math.cos(y), math.sin(y)
    u, v = math.cos(p), math.sin(p)
    return [[s, c*v, c*u], [-c, s*v, s*u], [0., -u, v]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'episode', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root, episode, out = args.root, args.episode, args.out
    src = root/'checkout/beliefmapnav_failure_research/scripts'
    hist = root/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    sys.path[:] = [str(src), *filter(None, read(hist)['paths'])]
    import numpy as np
    import habitat_sim as hs
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import run_config

    ident = read(episode/'identity.json')
    uid = ident['scene']+':'+str(ident['row_index'])
    row = next(v for v in geo.read_csv(root/'data/episode_master_index.csv') if v['episode_uid']==uid)
    run, flat, _ = run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep, mesh, _, groups, ds = geo.episode_geometry(row, run)
    if (ds != ident['shard_sha256'] or ep['start_position'] != ident['start_position'] or
            ep['start_rotation'] != ident['start_rotation'] or ep['object_category'] != ident['category']):
        raise ValueError('Episode identity mismatch')
    obs = []
    with (episode/'active/events.jsonl').open() as f:
        for e in map(json.loads, f):
            if e['event']=='obs':
                obs.append(e)
            if e['event']=='trigger':
                stop = e['t']
                break
        else:
            raise ValueError('No mobile review trigger')
    with (episode/'prefix.jsonl').open() as f:
        pre = [json.loads(next(f)) for _ in range(stop+1)]
    if [o['t'] for o in obs] != list(range(stop+1)) or [o['t'] for o in pre] != list(range(stop+1)):
        raise ValueError('Non-contiguous history')
    # The observer uses a trailing zero as a no-op to sample the last pre-action state.
    actions = [r['action'] for r in pre[:-1]]
    if not all(a in (1,2,3,4,5) for a in actions):
        raise ValueError('Unexpected action before trigger')
    specs, cam, tilt = sem.camera_and_actions(hs, flat)
    prefix = 'habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.'
    dp = {k[len(prefix):]:v for k,v in flat.items() if k.startswith(prefix)}
    lo, hi = dp['min_depth'], dp['max_depth']
    if ((dp['height'], dp['width'], dp['hfov'], lo, hi)!=(480,640,79,.5,5.) or
            not dp['normalize_depth'] or tilt!={4:30,5:-30} or
            any(dp[k]!=cam[k] for k in ('height','width','hfov','position','orientation')) or
            not np.isclose(dp['position'][1],.88)):
        raise ValueError('Unexpected camera model')
    depth = hs.CameraSensorSpec()
    depth.uuid, depth.sensor_type, depth.sensor_subtype = 'depth', hs.SensorType.DEPTH, hs.SensorSubType.PINHOLE
    depth.resolution = [dp['height'], dp['width']]
    depth.position, depth.orientation, depth.hfov = dp['position'], dp['orientation'], dp['hfov']
    cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
    cfg.agents[0].sensor_specifications = specs+[depth]
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = 0
    out.mkdir(parents=True, exist_ok=False)
    raw = {}
    eng = hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    try:
        # Shared replay helper computes labels/distances internally. Neither is used or exported.
        images, _, _, _, _ = sem.observe(hs, eng, ep, actions+[0], set(range(stop+1)),
                                         np.concatenate([v for _,_,v in groups]), tilt, retain_depth=raw)
    finally:
        eng.close()
    z = np.empty((stop+1,480,640), dtype=np.float32)
    bad_rgb, bad_depth = [], []
    for t, entry in enumerate(pre):
        if digest(images[t][None]) != entry['pre']['rgb']:
            bad_rgb.append(t)
        norm = (np.clip(raw[t].reshape(480,640),lo,hi)-lo)/(hi-lo)
        if digest(norm[None,:,:,None]) != entry['pre']['depth']:
            bad_depth.append(t)
        z[t] = np.where((norm>0)&(norm<1),lo+norm*(hi-lo),np.where(norm>=1,hi,lo))
    xyh = np.array([[*o['xy'], .88+r['gps'][1]-pre[0]['gps'][1]] for o,r in zip(obs,pre)])
    R = np.array([axes(o['yaw'],o['pitch']) for o in obs])
    paths = [Path(__file__), episode/'prefix.jsonl', episode/'active/events.jsonl', episode/'identity.json',
             hist, src/'probe_action_geometry.py', src/'probe_habitat_motion.py', src/'probe_semantic_windows.py']
    audit = dict(uid=uid, trigger=stop, n_frames=len(pre), n_actions=len(actions),
                 action_sha256=hashlib.sha256(bytes(actions)).hexdigest(), dataset=ds,
                 inputs={str(p):geo.checksum(p) for p in paths}, camera=dp, command=sys.argv,
                 commit=subprocess.check_output(['git','-C',str(Path(__file__).resolve().parent),'rev-parse','HEAD'],
                                                text=True).strip(),
                 version=hs.__version__, gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
                 n_rgb_exact=len(pre)-len(bad_rgb), n_depth_exact=len(pre)-len(bad_depth),
                 rgb_mismatch=bad_rgb, depth_mismatch=bad_depth,
                 axes='episode FLU. Columns right, down, forward. Logged yaw and pitch in degrees.',
                 valid=not (bad_rgb or bad_depth))
    if audit['valid']:
        np.savez_compressed(out/'frames.npz', xyh=xyh, R=R, z=z)
        audit['archive_sha256'] = geo.checksum(out/'frames.npz')
    with (out/'audit.json').open('x') as f:
        json.dump(audit,f,indent=2,allow_nan=False)
    print(uid,stop,audit['n_rgb_exact'],audit['n_depth_exact'],flush=True)
    if not audit['valid']:
        raise ValueError('Sensor hash mismatch, see audit.json')


if __name__=='__main__':
    main()
