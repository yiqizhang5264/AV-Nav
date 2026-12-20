"""Rebuild pre-action policy RGB-D and masks from one completed live episode.

Usage: ch4_guard_rebuild.py RESEARCH_ROOT RUN NEW_OUT [--all]
Default export includes every detected box, exposure, turn trigger, round and
terminal step. All actions and all four input streams are verified regardless
of export selection. No ground-truth observations enter the reconstruction.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

from ch4_assoc_env import Lab, check, digest, load, save, setup, sha
from ch4_live_signal import F, H, _surface


def segmenter(run,service):
    # Exact service and JPEG transport used at collection, no detector rerun.
    import cv2
    import torch
    import vlfm.vlm
    plans = []
    for path, h in load(run/'single_env.json')['service_snapshots'].items():
        f = Path(path)/'plan.json'
        check(digest(f) == h, 'service snapshot changed')
        s = load(f).get('ports', {}).get('sam')
        if s:
            plans.append(s)
    check(len(plans) == 1, 'ambiguous MobileSAM')
    spec = plans[0]
    vlfm.vlm.__path__ = [str(Path(spec['module']).parent)]
    from vlfm.vlm import sam, server_wrapper
    check(digest(sam.__file__) == spec['module_sha'] and
          digest(spec['weights']) == spec['weight_sha'], 'MobileSAM changes')
    codec = digest(server_wrapper.__file__)
    check(codec == '519b3680ba6d34d27dccdcc17544884e195d2b6bfd5b01357c6a39096d2a8e2b', 'JPEG codec')
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    # The standalone MobileSAM service uses the cuDNN default. Forcing
    # deterministic convolutions changes a few pixels near weak boundaries.
    torch.backends.cudnn.deterministic = False
    cv2.setNumThreads(1)
    if service:
        active=load(service/'plan.json')['ports']['sam']
        check(all(active[k]==spec[k] for k in ('weight_sha','module_sha','weights','module')),
              'service differs from the recorded one')
        check((service/'ready.json').is_file() and not (service/'released.json').exists(),'service state')
        net=sam.MobileSAMClient(active['port'])
    else:
        net = sam.MobileSAM(spec['weights'])

    def masks(rgb, frame, boxes):
        raw = np.zeros((len(boxes), 480, 640), bool)
        clean = np.zeros_like(raw)
        if len(boxes):
            pic = rgb if service else server_wrapper.str_to_image(server_wrapper.image_to_str(rgb, quality=90))
            for i, b in enumerate(boxes):
                raw[i] = net.segment_bbox(pic.copy(), b.tolist()) > 0
                m = _surface(frame, dict(box=b, mask=raw[i]))
                if m is not None:
                    clean[i] = m
        return raw, clean

    provenance = dict(weights=spec['weight_sha'], module=spec['module_sha'], codec=codec,
                      cv2=cv2.__version__, torch=torch.__version__, device=str(net.device) if not service else str(service),
                      deterministic=torch.backends.cudnn.deterministic,benchmark=torch.backends.cudnn.benchmark,
                      gpu_name=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    return masks, provenance


def camera(obs, logged, origin_z, transform):
    # ch4_sector_live.Controller.step uses GPS, compass and commanded pitch.
    # Replay.observe() uses a different convention for depth clipped at 0.5 m.
    y, z, x = obs['gps']
    yaw = float(obs['compass'].item())
    pose = np.array([-x, -y, H+float(z)-origin_z])
    axes = transform(pose, yaw, np.radians(-logged['pitch']), 0)[:3, :3].T
    check(np.array_equal(pose[:2], logged['xy']) and
          abs(math.degrees(yaw)-logged['yaw']) < 1.e-6, 'odometry')
    d = obs['depth'].reshape(480, 640)
    depth = np.where((d>0)&(d<1), .5+d*4.5, np.where(d>=1, 5., 0.)).astype('float32')
    return pose, axes, depth


def rebuild(root, run, out, every, service):
    events = list(map(json.loads, (run/'active/events.jsonl').read_bytes().splitlines()))
    obs = [e for e in events if e['event']=='obs']
    original = load(run/'executed.json')
    updates = {e['t']:e['info'] for e in events if e['event']=='update'}
    signals = {e['t']:e['info'] for e in events if e['event']=='signal'}
    selected = {0, len(obs)-1} | {e['t'] for e in events if e['event'] in
                                    ('signal','round','trigger','exposure','station_failure','return_to_native')}
    setup(root, run, out)
    from vlfm.utils import geometry_utils
    transform = geometry_utils.xyz_yaw_pitch_roll_to_extrinsic
    geometry_sha = digest(geometry_utils.__file__)
    check(geometry_sha == '3e7e65ed108bcb58b42aa88c17caeb8e5723f27c1443617e568cd706a38c13ea', 'geometry code')
    masks, source = segmenter(run,service)
    lab = Lab(run, out)
    rows, differences = [], []
    try:
        n = len(lab.records)
        check([x['t'] for x in obs] == list(range(n)) and
              [v['action'] for v in lab.records] == original['actions'], 'observation sequence')
        d = lab.cfg.habitat.simulator.agents.main_agent.sim_sensors.depth_sensor
        check((d.width,d.height,d.hfov,d.min_depth,d.max_depth,d.position[1]) ==
              (640,480,79,.5,5.,H) and d.normalize_depth, 'camera calibration')
        origin_z = float(lab.obs['gps'][1])
        for t, rec in enumerate(lab.records):
            check(rec['t']==t, 'noncontiguous')
            for stream in ('rgb','depth','gps','compass'):
                v = lab.obs[stream][None]
                check(sha(str((v.dtype.str,v.shape)).encode()+v.tobytes()) == rec['pre'][stream],
                      f'{stream} at {t}')
            o = obs[t]
            if every or t in selected or o['boxes']:
                frame = camera(lab.obs, o, origin_z, transform)
                pose, axes, depth = frame
                rgb = lab.obs['rgb']
                boxes = np.asarray([b for b,_ in o['boxes']], float).reshape(-1,4)
                scores = np.asarray([s for _,s in o['boxes']], float)
                raw, clean = masks(rgb, frame, boxes)
                valid = clean.any(axis=(1,2))
                if t in updates:
                    a = updates[t]
                    y,x = np.where(clean[a['index']])
                    extent = [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None
                    if extent != a['bbox']:
                        differences.append(dict(t=t,field='mask_bounds',observed=extent,expected=a['bbox']))
                info = signals.get(t,{})
                if info.get('folder'):
                    meta = run/'active/signal'/Path(info['folder']).name/'geometry.json'
                    if meta.is_file():
                        check(abs(load(meta)['height']-pose[2]) < 1.e-10, 'floor changed relative height')
                for b in info.get('candidates',[]):
                    if 'valid_depth' in b:
                        count = int(clean[b['index']].sum())
                        if count != b['valid_depth']:
                            differences.append(dict(t=t,field='valid_depth',observed=count,expected=b['valid_depth']))
                path = out/f't{t}.npz'
                np.savez_compressed(path, t=t, pose=pose, axes=axes, depth=depth, rgb=rgb, f=F,
                                    boxes=boxes, scores=scores, raw_masks=raw, masks=clean, valid=valid,
                                    yaw=o['yaw'], pitch=o['pitch'])
                rows.append(dict(t=t,boxes=len(boxes),surfaces=int(valid.sum()),sha256=digest(path)))
            lab.execute(rec['action'], 'rebuild')
            if t % 50 == 0:
                print(t,len(rows),'saved',len(differences),'mask differences',flush=True)
        result = lab.report()
        check(result['over'] and result['actions_sha']==original['executed_sha256'], 'terminal')
        check(all(abs(original['metrics']['metrics'][k]-v)<1.e-5 for k,v in result['metrics'].items()),
              'task metrics')
    finally:
        lab.close()
    save(out/'rebuild.json',dict(source_run=str(run),source_commit=load(run/'launch.json')['commit'],
         script=digest(__file__),input_sha=digest(run/'active/events.jsonl'),geometry=geometry_sha,
         model=source,frames=rows,verified_sensor_steps=n,mask_differences=differences,
         logged_updates=len(updates),outcome=result))
    print('steps', n,'frames',len(rows),'logged updates',len(updates),
          'mask differences',differences,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ['root','run','out']:
        cli.add_argument(k, type=Path)
    cli.add_argument('--all',action='store_true')
    cli.add_argument('--service',type=Path)
    p = cli.parse_args()
    rebuild(p.root.resolve(),p.run.resolve(),p.out.resolve(),p.all,p.service.resolve() if p.service else None)
