"""Offline paired HM3D first-view audit. Branch actions must already be frozen.

Usage: ch4_first_eval.py ROOT EPISODE PLANS_JSON OUTDIR
PLANS_JSON contains {"t":190, "branches":{"A":[2,3,1], "proposed":[...]}}.
No labels, simulator poses or outputs are returned to a planner. No STOP is issued.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys

from ch4_review_semantics import read, sha


def wrap(theta):
    return (theta + 180.) % 360. - 180.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'episode', 'plans_json', 'outdir'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--instance', type=int, default=561, help='Offline semantic ID only')
    parser.add_argument('--save-instances', action='store_true',
                        help='Write post-hoc instance IDs and depths of scored branches only')
    parser.add_argument('--all-poses',action='store_true',help='Audit every previously scored pose instead of only selected branches')
    args = parser.parse_args()
    root, episode, out = args.root, args.episode, args.outdir
    plan_bytes = args.plans_json.read_bytes()
    plan = json.loads(plan_bytes)
    t, branches, sid = plan['t'], plan['branches'], args.instance
    if args.all_poses:
        candidates=args.plans_json.with_name('candidates.json')
        branches={'pose_%03d'%i:v['actions'] for i,v in enumerate(read(candidates))}
    if not isinstance(branches, dict) or not branches or not 0 < t < 500:
        raise ValueError('Expected a pre-action trigger step and nonempty branch dictionary')
    for name, actions in branches.items():
        if (not re.fullmatch(r'[a-zA-Z0-9_-]+', name) or name.startswith('baseline_')
                or not isinstance(actions, list) or t + len(actions) > 500
                or any(type(a) is not int or a not in (1, 2, 3, 4, 5) for a in actions)):
            raise ValueError(f'Invalid branch {name!r}: expected a safe name and action list without STOP')
    if out.exists():
        raise FileExistsError(out)
    src = root / 'checkout/beliefmapnav_failure_research/scripts'
    hist = root / 'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json'
    sys.path[:] = [str(src), *filter(None, read(hist)['paths'])]
    import numpy as np
    import habitat_sim as hs
    import magnum as mn
    import quaternion
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import run_config
    from PIL import Image

    # Match ch4_review_semantics.py's sensor configuration and episode identity.
    ident = read(episode / 'identity.json')
    uid = ident['scene'] + ':' + str(ident['row_index'])
    row = next(r for r in geo.read_csv(root / 'data/episode_master_index.csv') if r['episode_uid'] == uid)
    run, flat, _ = run_config(Path(row['provenance_path']).with_name('stderr.log'))
    ep, mesh, key, groups, ds = geo.episode_geometry(row, run)
    assert ds == ident['shard_sha256'] and ep['start_position'] == ident['start_position']
    assert ep['start_rotation'] == ident['start_rotation'] and ep['object_category'] == ident['category']
    goals = [g for g in geo.load_dataset(Path(row['dataset_file']))[0]['goals_by_category'][key] if g['view_points']]
    views = np.concatenate([v for _, _, v in groups])
    pre = [json.loads(v) for v in (episode / 'prefix.jsonl').read_bytes().splitlines()[:t+1]]
    events = [json.loads(v) for v in (episode / 'active/events.jsonl').read_bytes().splitlines()]
    anchor = next(v for v in events if v['event'] == 'trigger' and v['t'] == t)
    observed = next(v for v in events if v['event'] == 'obs' and v['t'] == t)
    history = sorted({int(s) for s, _ in anchor['lineage']} | {t})
    prefix = [v['action'] for v in pre[:t]]
    assert [v['t'] for v in pre] == list(range(t+1)) and 0 not in prefix
    assert min(history) >= 0 and max(history) == t
    specs, cam, tilt = sem.camera_and_actions(hs, flat)
    assert cam['hfov'] == 79 and tilt == {4: 30, 5: -30}
    assert (cam['width'], cam['height']) == (640, 480)
    dp_key = 'habitat.simulator.agents.main_agent.sim_sensors.depth_sensor.'
    dp = {k[len(dp_key):]: v for k, v in flat.items() if k.startswith(dp_key)}
    for k in ('width', 'height', 'position', 'orientation', 'hfov'):
        assert dp[k] == cam[k], k
    depth = hs.CameraSensorSpec()
    depth.uuid, depth.sensor_type, depth.sensor_subtype = 'depth', hs.SensorType.DEPTH, hs.SensorSubType.PINHOLE
    depth.resolution = [dp['height'], dp['width']]
    depth.position, depth.orientation, depth.hfov = dp['position'], dp['orientation'], dp['hfov']
    cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
    cfg.agents[0].sensor_specifications = specs + [depth]
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = 0
    table = sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh', '.semantic.txt')))
    forward, turn = float(run['forward_m']), float(run['turn_deg'])
    origin = np.array(ep['start_position'])
    x, y, z, w = ep['start_rotation']
    R0 = quaternion.as_rotation_matrix(np.quaternion(w, x, y, z))
    basis = np.column_stack((-R0[:, 2], -R0[:, 0], R0[:, 1]))
    focal = 320 / math.tan(math.radians(cam['hfov'] / 2))
    rows, cols = np.indices((480, 640))
    rays = np.stack(((cols+.5-320)/focal, (240-rows-.5)/focal, -np.ones_like(rows)), axis=2)
    cell = .05
    out.mkdir(exist_ok=False, parents=True)

    def state_pose(state):
        camera = state.sensor_states['rgb']
        look = -quaternion.as_rotation_matrix(camera.rotation)[:, 2] @ basis
        return dict(xy=((state.position-origin) @ basis[:, :2]).tolist(),
                    yaw_deg=math.degrees(math.atan2(look[1], look[0])),
                    pitch_deg=math.degrees(math.asin(float(np.clip(look[2], -1., 1.)))),
                    world_position=state.position.tolist(), camera_world=camera.position.tolist(),
                    camera_wxyz=sem.q_wxyz(camera.rotation))

    def render():
        pose = agent.get_state()
        c = pose.sensor_states['rgb']
        for kind in ('depth', 'semantic'):
            other = pose.sensor_states[kind]
            assert np.allclose(c.position, other.position, atol=1e-6, rtol=0)
            q,r = map(np.asarray,(sem.q_wxyz(c.rotation),sem.q_wxyz(other.rotation)))
            # Sensor quaternions can accumulate common float32 scale drift.
            # Compare the sensor components as well as the normalized rotation.
            assert np.isfinite([q,r]).all() and min(np.linalg.norm(q-r),np.linalg.norm(q+r))<=1.e-6
            nq,nr = np.linalg.norm(q),np.linalg.norm(r)
            assert max(abs(nq-1.),abs(nr-1.))<1.e-5
            assert abs(np.dot(q/nq,r/nr)) >= 1.-1e-6
            result.setdefault('sensor_alignment',[]).append(
                dict(kind=kind,norm=[float(nq),float(nr)],dot=float(abs(np.dot(q,r))),
                     normalized=float(abs(np.dot(q/nq,r/nr)))))
        obs = engine.get_sensor_observations()
        return (np.ascontiguousarray(obs['rgb'][:, :, :3]), obs['semantic'].copy(),
                obs['depth'].copy(), c.position.copy(), sem.q_wxyz(c.rotation))

    def rgb_digest(rgb):
        return sha(str((rgb.dtype.str, rgb[None].shape)).encode() + rgb.tobytes())

    def analyze(name, rgb, labels, d, pos, rot):
        assert labels.shape == d.shape == rgb.shape[:2] == (480, 640)
        extra = {}
        if args.save_instances and not name.startswith('baseline_'):
            # Never written to or read from an online capture directory.
            folder = out / 'offline_instances'
            folder.mkdir(exist_ok=True)
            dest = folder / (name + '.npz')
            with dest.open('xb') as fp:
                np.savez_compressed(fp, labels=labels, depth=d)
            extra['instance_archive_sha256'] = sha(dest.read_bytes())
            extra['visible_categories'] = {
                str(int(k)): table.get(int(k), {}).get('category') for k in np.unique(labels)}
        mask = labels == sid
        v, u = np.nonzero(mask)
        valid = mask & np.isfinite(d) & (d > dp['min_depth']) & (d < dp['max_depth'])
        R = quaternion.as_rotation_matrix(np.quaternion(*rot))
        world = np.asarray(pos) + (rays[valid] * d[valid, None]) @ R.T
        voxels = set(map(tuple, np.rint(((world-origin) @ basis)/cell).astype(np.int32)))
        edge = [int((u == 0).sum()), int((u == 639).sum()), int((v == 0).sum()), int((v == 479).sum())]
        bounds, top = None, []
        if len(u):
            bounds = [int(u.min()), int(v.min()), int(u.max()), int(v.max())]
            roi = labels[v.min():v.max()+1, u.min():u.max()+1]
            ids, n = np.unique(roi, return_counts=True)
            top = [[int(ids[i]), table.get(int(ids[i]), {}).get('category'), int(n[i])]
                   for i in np.argsort(-n)[:5]]
        # Reproduce the two side bands in sector_live.check_shot, not a full validity test.
        sides = []
        for band in (slice(0, 32), slice(608, 640)):
            z = d[:, band]
            height = float(cam['position'][1]) + z * (rays[:, band] @ R[1, :])
            unknown = ~np.isfinite(z) | (z < .5)
            near = ~unknown & (np.abs(height) > .05) & (np.abs(z*rays[:, band, 0]) < .6)
            # Attribute the existing gate only in the frozen-action evaluator.
            sides.append(dict(near=int(near.sum()), unknown=int(unknown.sum()),
                              near_target=int((near & mask[:, band]).sum()),
                              near_other_or_unlabelled=int((near & ~mask[:, band]).sum())))
        filename = name + '.png'
        with (out / filename).open('xb') as fp:
            Image.fromarray(rgb).save(fp, format='PNG')
        if args.all_poses:
            # Kept apart from RGB; read only in post-hoc scoring.
            (out/'offline').mkdir(exist_ok=True)
            np.save(out/'offline'/(name+'.npy'),np.packbits(mask))
        return dict(image=filename, rgb_hash=rgb_digest(rgb), target_pixels=int(mask.sum()),
                    valid_depth_pixels=int(valid.sum()), bbox_xyxy_inclusive=bounds, bbox_top5=top,
                    edge_pixels_LRTB=edge, touches_edge=any(edge), sides_LR=sides,
                    side_bands_clear=not any(s['near'] + s['unknown'] for s in sides),
                    target_voxels_5cm=len(voxels), **extra), voxels

    result = dict(uid=uid, trigger_t=t, history_steps=history, instance=sid, shard_sha256=ds,
                  episode_sha256=ident['episode_sha256'], plans_sha256=sha(plan_bytes),
                  prefix_actions_sha256=sha(bytes(prefix)), cmd=sys.argv, version=hs.__version__,
                  gpu=os.getenv('CUDA_VISIBLE_DEVICES'), camera=cam, depth_range=[dp['min_depth'], dp['max_depth']],
                  forward_m=forward, turn_deg=turn, allow_sliding=run['allow_sliding'],
                  convention='Episode forward-left-up. Voxel indices rounded to nearest 5 cm, origin at start.',
                  scope='Frozen action replay, exposure only. Side bands alone cannot certify a review or STOP.',
                  inputs={str(p): geo.checksum(p) for p in [Path(__file__), episode/'prefix.jsonl',
                          episode/'active/events.jsonl', hist, src/'probe_action_geometry.py',
                          src/'probe_habitat_motion.py', src/'probe_semantic_windows.py']},
                  baseline={}, branches={})
    if args.all_poses:result['candidates_sha256']=geo.checksum(candidates)
    engine = hs.Simulator(hs.Configuration(cfg.sim_cfg, cfg.agents))
    try:
        agent = engine.get_agent(0)
        mapping = sem.goal_mapping(engine.semantic_scene, table, goals, row['target_category'])
        assert mapping['aligned'] and sid in [v['semantic_id'] for v in mapping['goals']]
        result['instance_category'] = table[sid]['category']
        for name, actions in branches.items():
            # Rebuild every branch from the start to reset all camera tilts exactly.
            labels, depths = {}, {}
            earlier = set(history[:-1]) if not result['baseline'] else set()
            rgb, _, frames, poses, _ = sem.observe(hs, engine, ep, prefix, earlier, views, tilt,
                                                  retain_labels=labels, retain_depth=depths)
            start = state_pose(agent.get_state())
            sensor = render()
            assert rgb_digest(sensor[0]) == pre[t]['pre']['rgb'], (name, 'trigger RGB mismatch')
            assert math.dist(start['xy'], observed['xy']) < .001
            assert abs(wrap(start['yaw_deg'] - observed['yaw'])) < .01
            assert abs(start['pitch_deg'] - observed['pitch']) < .01
            if not result['baseline']:
                history_voxels = set()
                for step in history:
                    if step == t:
                        frame = sensor
                    else:
                        frame = (rgb[step], labels[step], depths[step], frames[step]['sensor_position'],
                                 frames[step]['sensor_rotation_wxyz'])
                    assert rgb_digest(frame[0]) == pre[step]['pre']['rgb']
                    row_out, cells = analyze(f'baseline_t{step}', *frame)
                    row_out['new_vs_prior_history_5cm'] = len(cells - history_voxels)
                    history_voxels.update(cells)
                    result['baseline'][str(step)] = row_out
                result.update(start=start, history_voxels_5cm=len(history_voxels))
            xy = np.asarray(start['xy'])
            yaw, pitch = start['yaw_deg'], start['pitch_deg']
            path, collisions, short, max_error = 0., [], [], 0.
            for i, action in enumerate(actions):
                before = agent.get_state().position.copy()
                if action in (1, 2, 3):
                    if agent.act(action):
                        collisions.append(i)
                    if action == 1:
                        xy += forward * np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
                    else:
                        yaw = wrap(yaw + (turn if action == 2 else -turn))
                else:
                    rotation = mn.Quaternion.rotation(mn.Deg(tilt[action]), mn.Vector3.x_axis())
                    for item in agent._sensors.values():
                        item.node.rotation = item.node.rotation * rotation
                    pitch += tilt[action]
                current = agent.get_state()
                travel = float(np.linalg.norm(current.position-before))
                if action == 1 and travel < forward-.005:
                    short.append(i)
                path += travel
                max_error = max(max_error, math.dist(state_pose(current)['xy'], xy))
            actual = state_pose(agent.get_state())
            pos_err = math.dist(actual['xy'], xy)
            yaw_err = abs(wrap(actual['yaw_deg'] - yaw))
            pitch_err = abs(actual['pitch_deg'] - pitch)
            exposure, cells = analyze(name, *render())
            exposure.update(trigger_rgb_exact=True, exposure_t=t+len(actions), actions=actions,
                            steps=len(actions), forward_steps=actions.count(1), path_m=path,
                            collisions_zero_based=collisions, short_forward_zero_based=short,
                            expected_xy=xy.tolist(), expected_yaw_deg=yaw, expected_pitch_deg=pitch,
                            actual=actual, xy_error_m=pos_err, max_xy_error_m=max_error,
                            yaw_error_deg=yaw_err, pitch_error_deg=pitch_err,
                            motion_exact=not collisions and not short and max_error<.01
                                         and yaw_err<.1 and pitch_err<.1,
                            overlap_history_voxels_5cm=len(cells & history_voxels),
                            new_target_voxels_5cm=len(cells - history_voxels))
            result['branches'][name] = exposure
            print(name, exposure['motion_exact'], exposure['target_pixels'],
                  exposure['new_target_voxels_5cm'], actual['xy'], flush=True)
    finally:
        engine.close()
    with (out/'results.json').open('x') as fp:
        json.dump(result, fp, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
