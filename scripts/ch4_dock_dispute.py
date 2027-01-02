"""Audit concurrent opposite votes at verified STOP. No inference, no intervention.

A rectangle is not a segmentation. The output requests conflict review only.
Neither retrospective success nor ground truth can drive that request.
"""
from collections import Counter
import argparse
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np

from ch4_night_floor import ROOT, digest, dump, logs, read

BASE = ROOT/'ch4_night_cohort_20270102a'
EXTRA = ROOT/'ch4_night_delta_20270102a'


def box_support(cloud, frame, box):
    """ch4_sector_live.visible, followed by unique-pixel deduplication."""
    q = (cloud-frame['pose']) @ frame['axes']
    z = q[:, 2]
    uv = np.floor([320, 240] + float(frame['f'])*q[:, :2]/np.maximum(.01, z[:, None]))
    keep = ((z >= .5) & (z < 5) & (uv >= 0).all(1) & (uv < [640,480]).all(1))
    u, v = uv[keep].astype(int).T
    d = frame['depth'][v, u]
    ok = (d >= .5) & (d < 5) & (np.abs(d-z[keep]) <= .08)
    pix = np.unique(v[ok]*640+u[ok])
    x, y = pix % 640 + .5, pix // 640 + .5
    left, top, right, bottom = box
    inside = (x >= left) & (x < right) & (y >= top) & (y < bottom)
    return dict(points=int(ok.sum()), pixels=len(pix), within=int(inside.sum()))


def assess(bounds, boxes, frame, xy, poses):
    # The two surface sets refer to the same object and are not independent votes.
    if len(bounds) != 1 or len(boxes) != 1 or not poses:
        return dict(reason='not_unique')
    bound, = bounds
    if bound['votes'] != {'0':'no'} or bound['n'] != 1 or bound['usable'] != 1:
        return dict(reason='no_unique_usable_denial')
    box, score = boxes[0]
    a,b,c,d = box
    if not (0 <= a < c <= 640 and 0 <= b < d <= 480):
        return dict(reason='invalid_box')
    detail = {src:box_support(frame[src],frame,box) for src in ('historical','shared')}
    # Use a strict majority of depth-supported pixels, and the existing
    # docking support floor of 20, without tuning against any outcome.
    overlap = all(s['within'] >= 20 and 2*s['within'] > s['pixels'] for s in detail.values())
    gap = min(math.dist(xy, pos[:2]) for pos in poses)
    if not overlap:
        reason = 'insufficient_overlap'
    elif gap < .25-1e-5:
        reason = 'same_position'
    else:
        reason = 'request_check'
    return dict(reason=reason, support=detail, gap=gap, score=score, box=box)


def audit(row):
    path = Path(row['run'])/'active'
    data = (path/'events.jsonl').read_bytes()
    ev = [json.loads(s) for s in data.splitlines() if s.strip()]
    t = row['steps']-1
    get = lambda tag: [e for e in ev if e['event'] == tag]
    stop, = get('stop_approved')
    assert stop['t'] == t and row['end'] == 0
    review = get('review')[-1]
    req = get('review_request')[-1]
    assert review['verdict'] == 'positive' and req['t'] == review['t'] <= t
    assert req['track'] == stop['track'] and req['views'][0]['plan_key'] == stop['plan_key']
    obs, = [q for q in get('obs') if q['t'] == t]
    votes = [q for q in get('native_bound') if review['t'] <= q['t'] <= t]
    negative = [q['t'] for q in votes if 'no' in q['votes'].values()]
    current = [q for q in votes if q['t'] == t]
    detail = dict(reason='no_stop_frame_denial')
    if t in negative:
        with np.load(path/'stop_inputs.npz',allow_pickle=False) as frame:
            detail = assess(current,obs['boxes'],frame,obs['xy'],[v['pose'] for v in req['views']])
        if 'support' in detail:
            stand = get('stand_check')[-1]
            assert stand['t'] == t
            for src, name in [('historical','legacy'), ('shared','shared')]:
                assert detail['support'][src]['points'] == stand[name]['pixels_supported']
    return dict(uid=row['uid'],version=row['version'],category=row['category'],run=row['run'],
                time=t, review=review['t'], views=len(req['views']), negative=negative,
                stop_no=t in negative, evidence=detail, hash=digest(data),
                baseline=row['original'],success=row['success'],distance=row['distance'])


def main(limit,dest):
    if dest.resolve().parent != ROOT or not dest.name.startswith('ch4_dock_dispute_'):
        raise ValueError('use an independent new results folder')
    rows = [v for v in logs(BASE/'index.jsonl') if v['kind']=='main']
    if limit < len(rows):
        raise ValueError('snapshot predates cohort')
    for i in range(len(rows)+1,limit+1):
        record = read(EXTRA/f'{i:04d}.json')
        assert record['order']==i
        rows.append(record['outcome'])
    assert len(rows)==len(set(v['uid'] for v in rows))==limit
    active = [v for v in rows if v['stop'].endswith('_dock')]
    dest.mkdir()
    cfg = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
               total=limit,active=len(active),cohort=digest(dump([(v['uid'],v['run']) for v in rows]).encode()))
    (dest/'manifest.json').write_text(dump(cfg))
    counts = Counter()
    with (dest/'audit.jsonl').open('x') as writer, (dest/'errors.jsonl').open('x') as err:
        for r in active:
            try:
                a = audit(r)
                writer.write(dump(a)+'\n')
                counts[a['evidence']['reason']]+=1
            except Exception as exc:
                err.write(dump(dict(uid=r['uid'],error=repr(exc)))+'\n')
                counts['error']+=1
            time.sleep(.025)
    print(cfg,dict(counts))
    (dest/'done.json').write_text(dump(dict(counts)))
    if counts['error']:
        raise RuntimeError('inspect missing records')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('limit',type=int)
    ap.add_argument('dest',type=Path)
    opt=ap.parse_args()
    main(opt.limit,opt.dest)
