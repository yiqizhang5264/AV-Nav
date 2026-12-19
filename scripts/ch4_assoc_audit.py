"""Offline-only audit of already frozen masks and correspondences.

python -B scripts/ch4_assoc_audit.py EVALDIR MASKDIR NEW.json [--matches MATCHES.npz]

EVALDIR is the output of ch4_first_eval.py --save-instances with the three
designated t224/t244/t257 branches. MASKDIR holds A/B/C.npz (and optionally
A_alt.npz, etc.) with mask, rgb, depth, pose (camera XYZ), axes (RDF columns).
MATCHES.npz contains accepted pixel pairs, e.g. A__B or A_alt__C, as integer
Nx4 arrays in source x, source y, destination x, destination y order.
No policy or online decision module imports this script.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def require(ok, what):
    if not ok:
        raise ValueError('Audit mismatch: ' + what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rate(num, den):
    return float(num) / den if den else None


def stats(values):
    if not len(values):
        return None
    return {k: float(x) for k, x in zip(('median', 'p95', 'max'), np.quantile(values, [.5, .95, 1]))}


def histogram(label, categories):
    ids, counts = np.unique(label, return_counts=True)
    return [dict(instance=int(ids[i]), category=categories.get(str(int(ids[i]))),
                 pixels=int(counts[i])) for i in np.argsort(-counts)]


def camera_axes(pose):
    yaw, tilt = np.radians([pose['yaw_deg'], pose['pitch_deg']])
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(tilt), np.sin(tilt)
    return np.column_stack(([s, -c, 0], [c*b, s*b, -a], [c*a, s*a, b]))


def load_view(evaldir, archive, branch, target, limits):
    name = archive.stem
    key = 't' + str(branch['exposure_t'])
    inst = evaldir / 'offline_instances' / (key + '.npz')
    require(digest(inst) == branch['instance_archive_sha256'], 'labels ' + key)
    with np.load(inst, allow_pickle=False) as z:
        labels, raw = z['labels'], z['depth']
    with np.load(archive, allow_pickle=False) as z:
        rgb, m = z['rgb'], z['mask'].squeeze()
        depth, pose, axes = z['depth'].squeeze(), z['pose'], z['axes']
    require(labels.shape == m.shape == raw.shape == depth.shape == (480, 640), 'shapes ' + name)
    require(rgb.dtype == np.uint8 and rgb.shape == (480, 640, 3), 'RGB array ' + name)
    require(np.isin(m, [0, 1, 255]).all(), 'binary mask ' + name)
    mask = m.astype(bool)
    require(int((labels == target).sum()) == branch['target_pixels'], 'target count ' + name)
    raw_hash = sha256(rgb.tobytes()).hexdigest()
    replay_hash = sha256(str((rgb.dtype.str, rgb[None].shape)).encode() + rgb.tobytes()).hexdigest()
    with Image.open(evaldir / branch['image']) as im:
        require(replay_hash == branch['rgb_hash'] and np.array_equal(rgb, np.asarray(im)), 'RGB ' + name)
    actual = branch['actual']
    require(pose.shape == (3,) and np.linalg.norm(pose[:2]-actual['xy']) < .001, 'XY ' + name)
    z_ref = actual['camera_world'][1] - actual['world_position'][1]
    require(abs(pose[2] - z_ref) < .001, 'camera height ' + name)
    require(axes.shape == (3,3) and np.allclose(axes, camera_axes(actual), atol=1.e-4, rtol=0),
            'camera axes ' + name)
    good = np.isfinite(raw) & (raw > limits[0]) & (raw < limits[1])
    require(good.any() and np.allclose(depth[good],raw[good], atol=1.e-4, rtol=0), 'depth ' + name)
    n, hits = int(mask.sum()), int((mask & (labels == target)).sum())
    row = dict(t=branch['exposure_t'], archive_sha256=digest(archive),
               rgb_sha256=raw_hash, replay_rgb_hash=replay_hash, rgb_verified=True,
               pose_verified=True, valid_depth_checked=int(good.sum()), mask_pixels=n,
               valid_mask_pixels=int((mask & good).sum()), target_pixels_in_mask=hits,
               target_pixels_in_frame=branch['target_pixels'], target_purity=rate(hits, n),
               target_recall=rate(hits, branch['target_pixels']),
               histogram=histogram(labels[mask], branch['visible_categories']))
    world = Rotation.from_quat(np.roll(actual['camera_wxyz'], -1)).as_matrix()
    frame = dict(mask=mask, labels=labels, good=good, d=raw, R=world,
                 origin=np.array(actual['camera_world']))
    return row, frame


def pair_audit(src, dst, pixels, target, focal):
    require(pixels.ndim == 2 and pixels.shape[1] == 4 and pixels.dtype.kind in 'iu', 'pixel pairs')
    require((pixels >= 0).all() and (pixels < [640,480,640,480]).all(), 'pixel range')
    x,y,u,v = pixels.astype(np.int64).T
    a,b = src['labels'][y,x], dst['labels'][v,u]
    n = len(x)
    joint = int(((a == target) & (b == target)).sum())
    correct = (a == target) & (b == target)
    valid = src['good'][y,x] & dst['good'][v,u]
    # Independently reproject with recorded world camera quaternions, rather
    # than reusing the algorithm's FLU pose transform or its match counts.
    rays = np.column_stack(((x[valid]-319.5)/focal,(239.5-y[valid])/focal,-np.ones(valid.sum())))
    world = (rays * src['d'][y[valid],x[valid],None]) @ src['R'].T + src['origin']
    q = (world - dst['origin']) @ dst['R']
    fwd = -q[:,2] > 0
    z = -q[fwd,2]
    du = 319.5 + focal*q[fwd,0]/z - u[valid][fwd]
    dv = 239.5 - focal*q[fwd,1]/z - v[valid][fwd]
    dz = np.abs(z - dst['d'][v[valid][fwd],u[valid][fwd]])
    ids, freq = np.unique(np.column_stack((a,b)), axis=0, return_counts=True)
    return dict(pairs=n, source_unique=len(np.unique(y*640+x)), destination_unique=len(np.unique(v*640+u)),
                source_in_mask=int(src['mask'][y,x].sum()), destination_in_mask=int(dst['mask'][v,u].sum()),
                both_target=joint, target_pair_purity=rate(joint,n), one_target=int(((a==target)^(b==target)).sum()),
                neither_target=int(((a!=target)&(b!=target)).sum()),
                equal_raw_id_including_unlabelled=int((a==b).sum()),
                source_unique_both_target=int(len(np.unique((y*640+x)[correct]))),
                destination_unique_both_target=int(len(np.unique((v*640+u)[correct]))),
                valid_depth_pairs=int(valid.sum()), projected_in_front=int(fwd.sum()),
                projection_error_px=stats(np.hypot(du,dv)), depth_residual_m=stats(dz),
                id_pairs=[dict(source=int(ids[i,0]), destination=int(ids[i,1]), count=int(freq[i]))
                          for i in np.argsort(-freq)])


def audit(evaldir, folder, matches=None):
    doc = json.loads((evaldir/'results.json').read_bytes())
    require(doc['uid']=='p53SfW6mjZe:42' and doc['instance']==561 and doc['trigger_t']==190
            and doc['episode_sha256']=='2d374308637a96fc3cc39c53e42055cf3b9cada949d83d0f5b1264f4e261c998',
            'episode identity')
    require(doc['camera']['hfov']==79, 'camera')
    focal = 320 / np.tan(np.deg2rad(39.5))
    mapping = dict(A=224, B=244, C=257)
    result = dict(uid=doc['uid'], instance=doc['instance'], episode_sha256=doc['episode_sha256'],
                  replay_sha256=digest(evaldir/'results.json'), code_sha256=digest(Path(__file__)),
                  views={}, pairs={},
                  scope='Post-hoc only. Pixel pairs can repeat and are not independent trials. '
                        'Purity uses the exact instance ID, including no exemptions for attached objects.')
    frames = {}
    for path in sorted(folder.glob('*.npz')):
        if not re.fullmatch(r'[ABC](?:_[a-zA-Z0-9_]+)?', path.stem):
            continue
        t = mapping[path.stem[0]]
        branch = doc['branches']['t'+str(t)]
        require(branch['exposure_t']==t and branch['trigger_rgb_exact'], 'replay time')
        result['views'][path.stem], frames[path.stem] = load_view(
            evaldir, path, branch, doc['instance'], doc['depth_range'])
    require(set(mapping).issubset(frames), 'missing designated image(s)')
    if matches is not None:
        result['matches_sha256'] = digest(matches)
        with np.load(matches, allow_pickle=False) as arrays:
            for key in arrays.files:
                a,b = key.split('__')
                result['pairs'][key] = pair_audit(frames[a],frames[b],arrays[key],doc['instance'],focal)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('evaldir','folder','output'):
        p.add_argument(name,type=Path)
    p.add_argument('--matches',type=Path)
    args=p.parse_args()
    report=audit(args.evaldir,args.folder,args.matches)
    with args.output.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    for k,v in report['views'].items():
        print(k, v['target_pixels_in_mask'], '/', v['mask_pixels'], v['histogram'][:2])
    for k,v in report['pairs'].items():
        print(k, v['both_target'], '/', v['pairs'], v['depth_residual_m'])
