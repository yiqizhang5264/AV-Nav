"""Render both the recorded view and a level camera on the same recorded body pose."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import cv2
import habitat_sim as hs
import numpy as np


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main(root, out):
    sys.path.insert(0, str(root / 'scripts'))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start, run_config
    from restore_native_sensor_snapshot import apply

    uid = 'wcojb4TFT35:81'
    idx, = [r for r in geo.read_csv(root / 'data/episode_master_index.csv') if r['episode_uid'] == uid]
    with gzip.open(root / 'diagnostics/module_events_02/timeline.jsonl.gz', 'rt') as stream:
        rows = next(r['rows'] for r in map(json.loads, stream) if r['episode_uid'] == uid)
    with (root / 'diagnostics/full_opportunities_01/episodes.jsonl').open() as stream:
        cached = next(r['cached_distance_trace_m'] for r in map(json.loads, stream) if r['episode_uid'] == uid)
    assert len(rows) == 500 and len(cached) == 501
    run, flat, config_ref = run_config(Path(idx['provenance_path']).with_name('stderr.log'))
    ep, mesh, goalkey, groups, dsha = geo.episode_geometry(idx, run)
    specs, camera, tilt = sem.camera_and_actions(hs, flat)
    if camera['orientation'] != [0, 0, 0]:
        raise RuntimeError('Specified zero pitch is not the default sensor configuration')
    cfg, _ = motion.create_config(hs, idx, ep, mesh, run, flat)
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = 0
    cfg.agents[0].sensor_specifications = specs
    goals = [g for g in geo.load_dataset(Path(idx['dataset_file']))[0]['goals_by_category'][goalkey] if g['view_points']]
    table = sem.semantic_table(mesh.with_name(mesh.name.replace('.basis.navmesh', '.semantic.txt')))
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=False)
    frames=out/'frames'
    frames.mkdir()
    sim = hs.Simulator(hs.Configuration(cfg.sim_cfg, cfg.agents))
    try:
        assert hs.__version__.split('+')[0] == '0.2.5' and max(check_start(sim, ep)) < 1e-5
        ag = sim.get_agent(0)
        mapping = sem.goal_mapping(sim.semantic_scene, table, goals, idx['target_category'])
        assert mapping['aligned']
        ids = [x['semantic_id'] for x in mapping['goals']]
        distances = geo.distance_query(hs, sim.pathfinder, np.concatenate([g[2] for g in groups]))
        horizontal = {k: s.node.rotation for k, s in ag._sensors.items()}

        def observe():
            obs = sim.get_sensor_observations()
            rgb, seg = np.ascontiguousarray(obs['rgb'][:, :, :3]), np.ascontiguousarray(obs['semantic'])
            return rgb, seg, {i: int(np.count_nonzero(seg == i)) for i in ids}

        def pose():
            s = ag.get_state()
            return np.array([*s.position, s.rotation.x, s.rotation.y, s.rotation.z, s.rotation.w])

        def set_angles(angles):
            for key, sensor in ag._sensors.items():
                sensor.node.rotation = angles[key]

        def tile(rgb, labels, counts, legend):
            pic = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            mask = np.isin(labels, ids).astype(np.uint8)
            curves, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(pic, curves, -1, (0, 190, 255), 2)
            caption = np.full((34, pic.shape[1], 3), 22, np.uint8)
            cv2.putText(caption, f'{legend}  |  legal px {sum(counts.values())}', (9,23), cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),1,cv2.LINE_AA)
            return np.vstack([caption,pic])

        records, panels, yaws, upper_regions = [], {}, {}, {}
        best_gain = 0
        pitch = 0
        for t, row in enumerate(rows):
            assert t == row['policy_step']
            angles = {k: s.node.rotation for k, s in ag._sensors.items()}
            initial = pose()
            body_rot = ag.scene_node.rotation
            rgb, seg, counts = observe()
            if t in (28, 36, 243, 244, 245, 246):
                upper_regions[t]=[dict(instance=int(i),pixels=int(n),annotation=table.get(int(i)))
                                  for i,n in zip(*np.unique(seg[:seg.shape[0]//2,:],return_counts=True))]
            ref, _, valid, meta = sem.archived_panel(cv2, Path(idx['image_dir']) / f'{t}.jpg', camera)
            thumb = cv2.resize(cv2.resize(rgb, tuple(meta['source_panel_size'])), sem.COMPARE_SIZE, interpolation=cv2.INTER_AREA)
            errors = sem.errors(ref, thumb, valid)
            matched = (errors['mae'] <= sem.GATES['max_mae'] and errors['p95'] <= sem.GATES['max_p95'] and
                       meta['used_fraction_below_title'] >= sem.GATES['min_image_fraction'])
            if pitch:
                set_angles(horizontal)
                rgb_level, seg_level, counts_level = observe()
            else:
                rgb_level, seg_level, counts_level = rgb, seg, counts
            if t in (241,243,244,245,246,253,254,255,268,269,273,351,499):
                for name, image, labels in [('original',rgb,seg),('level',rgb_level,seg_level)]:
                    file=frames/f'{name}_{t}.png'
                    assert cv2.imwrite(str(file),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
                    assert digest(cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB))==digest(image)
                    mask=np.where(np.isin(labels,ids),labels,0).astype(np.uint16)
                    assert cv2.imwrite(str(frames/f'{name}_{t}_mask.png'),mask)
            assert np.array_equal(pose(), initial)
            if t in (243,246,499):
                sweep = []
                chosen = None
                for k in range(12):
                    frame, labels, c = observe()
                    n = sum(c.values())
                    sweep.append(dict(right_deg=30*k, by_instance=c, rgb_sha=digest(frame)))
                    if chosen is None or n > chosen[0]:
                        chosen = (n,tile(frame,labels,c,f't{t} level / right {30*k} deg'))
                    ag.act(3)
                ag.scene_node.rotation = body_rot
                assert np.allclose(pose(), initial, rtol=0, atol=1e-6)
                panels[t] = (tile(rgb,seg,counts,f't{t} recorded / pitch {pitch:+g} deg'),
                             tile(rgb_level,seg_level,counts_level,f't{t} level / same heading'),chosen[1])
                yaws[t] = sweep
            if pitch and sum(counts_level.values()) - sum(counts.values()) > best_gain:
                best_gain = sum(counts_level.values()) - sum(counts.values())
                panels['best'] = (tile(rgb,seg,counts,f't{t} recorded / pitch {pitch:+g} deg'),
                                  tile(rgb_level,seg_level,counts_level,f't{t} level / same heading'))
            if pitch or t in yaws:
                set_angles(angles)
                after_rgb, after_seg, _ = observe()
                assert digest(after_rgb) == digest(rgb) and digest(after_seg) == digest(seg)
            d = distances(initial[:3]); assert abs(d-cached[t]) <= .01
            records.append(dict(t=t,action=row['action'],mode=row['mode'],line=row['action_line'],pitch_deg=pitch,
                                d=d,cached_d=cached[t],body=initial.tolist(),original=counts,horizontal=counts_level,
                                original_rgb_sha=digest(rgb),level_rgb_sha=digest(rgb_level),photo_matched=matched,
                                photo_mae=errors['mae'],photo_p95=errors['p95']))
            apply(ag,row['action'],tilt)
            pitch += tilt.get(row['action'],0)
        end_error = abs(distances(pose()[:3])-cached[-1]); assert end_error < .01
        with (out/'steps.jsonl').open('x') as stream:
            for rec in records: print(json.dumps(rec),file=stream)
        slices={}
        for name,group in [('all',records),('down',[r for r in records if r['pitch_deg']<0]),('up',[r for r in records if r['pitch_deg']>0])]:
            slices[name]={}
            for face in ('original','horizontal'):
                values=[sum(r[face].values()) for r in group]; peak=max(values)
                slices[name][face]=dict(frames=len(group),nonzero=sum(x>0 for x in values),one_percent=sum(x>=3072 for x in values),
                                       max_pixels=peak,max_t=group[values.index(peak)]['t'],positive_ts=[r['t'] for r,v in zip(group,values) if v>0])
        report=dict(uid=uid,source=idx['stdout_path'],image_dir=idx['image_dir'],dataset_sha256=dsha,command_changes=tilt,
                    goals=mapping['goals'],config=config_ref,photo_matches=sum(r['photo_matched'] for r in records),
                    max_mae=max(r['photo_mae'] for r in records),max_p95=max(r['photo_p95'] for r in records),
                    max_distance_error=max(abs(r['d']-r['cached_d']) for r in records),terminal_error=end_error,
                    counterfactual_sensor_restore_checks=sum(1 for r in records if r['pitch_deg'] or r['t'] in yaws),
                    method='Level camera rotates RGB and semantic about the unchanged camera origin; body position and yaw unchanged. Each changed state restores original RGB and labels exactly.',
                    slices=slices,sweeps=yaws,upper_half=upper_regions,
                    stair_like_scene_annotations={i:v for i,v in table.items() if any(k in v['category'].lower() for k in ('stair','step','landin','rail','ladder'))},
                    script_sha=geo.checksum(Path(__file__)),action_sha=digest(np.asarray([r['action'] for r in records],np.uint8)))
        (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        pic=np.vstack([np.hstack(panels[t]) for t in (243,246,499)])
        assert cv2.imwrite(str(out/'same_pose_comparison.jpg'),pic,[cv2.IMWRITE_JPEG_QUALITY,90])
        if 'best' in panels:
            assert cv2.imwrite(str(out/'best_horizontal_recovery.jpg'),np.hstack(panels['best']))
        print(json.dumps({k:v for k,v in report.items() if k in ('photo_matches','max_mae','max_p95','max_distance_error','slices')}))
    finally:
        sim.close()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args();main(args.root.resolve(),args.out.resolve())
