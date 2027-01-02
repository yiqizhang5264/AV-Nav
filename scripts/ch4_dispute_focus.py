"""Test whether blind recognition follows a distractor outside the registered box.

Offline only. Keep the same poses, field of view, object pixels, prompt and token
grid as the frozen two-view arm. Shift only the distant background toward gray.
"""
import argparse
import io
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

import ch4_dispute_blind as paired
from ch4_night_floor import ROOT, read, logs, digest

PREV = ROOT / 'ch4_dispute_blind_20270102a'
PLAN_HASH = '0ff1f557e5c8f5b9b2b162390c82dffe5ad225d8d51912279d221774c998f46b'


def focus(view):
    pose, box, png = view
    with Image.open(io.BytesIO(png)) as im:
        w, h = im.size
        rgb = np.array(im.convert('RGB'), dtype=np.uint16)
    x, y, u, v = box
    if not (0 <= x < u <= w and 0 <= y < v <= h):
        raise ValueError('bad pixel box')
    dx, dy = (u-x)/4, (v-y)/4
    x0, y0 = max(0, math.floor(x-dx)), max(0, math.floor(y-dy))
    x1, y1 = min(w, math.ceil(u+dx)), min(h, math.ceil(v+dy))
    reduced = (rgb + 3*128 + 2)//4
    reduced[y0:y1, x0:x1] = rgb[y0:y1, x0:x1]
    buf = io.BytesIO()
    Image.fromarray(reduced.astype(np.uint8)).save(buf, format='PNG')
    return pose, box, buf.getvalue()


def prepare(src):
    meta, views = paired.material(src)
    altered = [focus(v) for v in views]
    return dict(meta, images=[digest(v[2]) for v in altered]), altered


def plan():
    assert digest((PREV/'plan.json').read_bytes()) == PLAN_HASH
    old = read(PREV/'plan.json')
    assert old['prompt'] == paired.judge.PROMPT
    src = {x['uid']: x for x in logs(paired.SOURCE/'audit.jsonl')}
    rows = []
    for index, row in enumerate(old['rows']):
        if row['views'] != 2:
            continue
        # Check the published input hashes, blind to both replies when
        # constructing the follow-up packet. No filtering by predictions.
        assert (PREV/f'result_{index:02d}.json').exists()
        meta, views = paired.material(src[row['uid']])
        assert all(row[k] == v for k, v in meta.items())
        assert digest(paired.encode(paired.packet(views))) == row['request_sha']
        altered = [focus(v) for v in views]
        payload = paired.encode(paired.packet(altered))
        rows.append(dict(row, reference_index=index, reference_sha=row['request_sha'],
                         reference_images=row['images'], images=[digest(v[2]) for v in altered],
                         request_sha=digest(payload)))
        time.sleep(.04)
    assert len(rows) == len(set(x['uid'] for x in rows)) == 14
    return dict(old, rows=rows, reference=PLAN_HASH, reference_commit=old['commit'],
                transform='pad each side by 25% of width/height. outside: round((pixel+3*128)/4)')


def main(folder, run):
    import fcntl
    if folder.parent != ROOT or not folder.name.startswith('ch4_dispute_focus_'):
        raise ValueError('dedicated run required')
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if not run:
        p = plan()
        folder.mkdir()
        paired.save(folder/'plan.json',dict(p,commit=commit))
        print('ready',len(p['rows']))
        return
    with (folder/'lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        p = read(folder/'plan.json')
        assert commit == p['commit'] and p['reference'] == PLAN_HASH
        assert int(os.environ['OMP_NUM_THREADS']) == p['threads']
        paired.infer(folder, prepare)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('folder', type=Path)
    args.add_argument('--run',action='store_true')
    opts = args.parse_args()
    main(opts.folder.resolve(),opts.run)
