"""Offline, frozen-action case study. Requires the exported #561 mesh, never used online.
Run python -B scripts/ch4_c_framing_audit.py RUNS EVIDENCE OUTPUT.json.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ch4_trip_geometry import corners, project


def load(path):
    return json.loads(path.read_bytes())


def events(folder):
    return [json.loads(row) for row in (folder / 'active/events.jsonl').read_bytes().splitlines()]


def minimum_center(points):
    hull = points[ConvexHull(points).vertices]
    edge = np.roll(hull, -1, axis=0) - hull
    best = math.inf
    for u in edge / np.linalg.norm(edge, axis=1)[:, None]:
        frame = np.column_stack((u, [-u[1], u[0]]))
        flat = hull @ frame
        area = np.prod(np.ptp(flat, axis=0))
        if area < best:
            center = (flat.min(0) + flat.max(0)) @ frame.T / 2
            best = area
    return center


def screen(vertices, geometry, xy, yaw, pitch):
    u, v, z = project(vertices, geometry, xy, yaw, pitch)
    outside = (u < 0) | (u > 640) | (v < 0) | (v > 480) | (z <= 0)
    return dict(uv=[float(u.min()), float(v.min()), float(u.max()), float(v.max())],
                outside=int(outside.sum()))


def audit(runs, evidence):
    old = runs / 'ch4_full_s42_20261218_a/run03'
    new = runs / 'ch4_axis90_20261219a/probe03'
    fixed = runs / 'ch4_joint_20261218/trip01'
    ident = load(old / 'identity.json')
    branches = {}
    for folder in ('eval', 'second'):
        doc = load(evidence / folder / 'results.json')
        assert doc['uid'] == 'p53SfW6mjZe:42' and doc['instance'] == 561
        assert doc['shard_sha256'] == ident['shard_sha256'] and doc['camera']['hfov'] == 79
        assert not branches.keys() & doc['branches'].keys()
        branches.update(doc['branches'])
    current = branches['new_C']
    assert current['actions'] == load(new / 'report.json')['actions']
    assert current['rgb_hash'] == load(new.parent / 'edge03_results.json')['branches']['t260']['rgb_hash']
    origin = ident['start_position']
    start = Rotation.from_quat(ident['start_rotation']).as_matrix()
    basis = np.column_stack((-start[:, 2], -start[:, 0], start[:, 1]))
    raw = load(evidence / 'instance.json')
    assert '023fca378d9ae3b98f08b5dbde5bfe6b7598f3f0e3946d63caf65d2584f77cd3' in raw['sources'].values()
    vertices = (np.asarray(raw['vertices']) - origin) @ basis
    assert vertices.shape == (1165, 3)
    center = minimum_center(vertices[:, :2])
    f = 320 / math.tan(math.radians(39.5))
    previous = next(e for e in events(old) if e['event']=='proposal' and e['t']==244)
    new_plan = next(e for e in events(new) if e['event']=='proposal' and e['t']==246)
    g = dict(new_plan['geometry'], focal=f)
    g['center'] = np.asarray(g['center'])
    goal = new_plan['plan']['goals'][2]['xy']
    rows = {}

    def record(k, xy, yaw, pitch, version=None):
        geo = g if version is None else dict(version['geometry'], focal=f)
        geo['center'] = np.asarray(geo['center'])
        xy = np.asarray(xy)
        result = dict(xy=xy.tolist(), yaw=yaw, pitch=pitch, radius_mesh=math.dist(center, xy),
                      mesh=screen(vertices, geo, xy, yaw, pitch))
        if k != 'fixed_C':
            result['box'] = screen(corners(geo), geo, xy, yaw, pitch)
            result['estimate_distance'] = math.dist(geo['center'], xy)
            result['center_error_m'] = math.dist(geo['center'], center)
            if version is None:
                result['goal_error_m'] = math.dist(goal,xy)
        rows[k] = result
        return result

    sta = next(x for x in load(fixed / 'poses.json') if x['name']=='r1_C1')
    pos = (np.asarray(sta['position']) - origin) @ basis
    look = -Rotation.from_quat(np.roll(sta['rotation'], -1)).as_matrix()[:, 2] @ basis
    record('fixed_C', pos[:2], math.degrees(math.atan2(look[1],look[0])), math.degrees(math.asin(look[2])))
    shot = new_plan['report']['shots']['C']
    record('planned_C2', goal, shot['yaw'], shot['pitch'])
    for k, x in branches.items():
        a = x['actual']
        r = record(k,a['xy'],a['yaw_deg'],a['pitch_deg'],previous if k.startswith('old_') else None)
        r.update(motion_exact=x['motion_exact'], collisions=x['collisions_zero_based'],
                 edge=x['edge_pixels_LRTB'], pixels=x['target_pixels'], bands=x['sides_LR'],
                 steps=x['steps'], path_m=x['path_m'], rgb_hash=x['rgb_hash'])
    at = np.asarray(rows['new_C']['xy'])
    valid = {}
    for pitch in (0,-30,30,-60,60):
        valid[str(pitch)] = [y for y in range(-180,180) if screen(vertices,g,at,y,pitch)['outside']==0]
    assert rows['new_C']['motion_exact'] and rows['lateral_upper']['motion_exact']
    assert abs(math.dist(rows['lateral_upper']['xy'],at)-.25)<1e-4
    assert rows['lateral_upper']['mesh']['outside']==0
    return dict(center=center.tolist(), count=len(vertices), valid_yaws_by_pitch_deg=valid, rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('runs','evidence','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    info=audit(args.runs,args.evidence)
    with args.output.open('x') as f:
        json.dump(info,f,allow_nan=False,indent=2)
