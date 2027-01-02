"""One additional control for the blind pair audit: STOP frame alone.

Only the last RGB, the mapped candidate box and pose enter the frozen packet.
No online worker, navigation goal, knowledge of STOP or other input to the model.
"""
import argparse
import os
from pathlib import Path
import subprocess
import time

import ch4_dispute_blind as paired
from ch4_dispute_focus import PREV, PLAN_HASH
from ch4_night_floor import ROOT, digest, logs, read


def last(meta, views):
    if len(views)!=2 or len(meta['images'])!=2:
        raise ValueError('a verified pair is required')
    if [digest(v[2]) for v in views]!=meta['images']:
        raise ValueError('source frame mismatch')
    return dict(meta,images=meta['images'][1:]),views[1:]


def prepare(src):
    return last(*paired.material(src))


def plan():
    assert digest((PREV/'plan.json').read_bytes())==PLAN_HASH
    prev=read(PREV/'plan.json')
    assert prev['prompt']==paired.judge.PROMPT
    source={s['uid']:s for s in logs(paired.SOURCE/'audit.jsonl')}
    rows=[]
    for n,x in enumerate(prev['rows']):
        if x['views']!=2:
            continue
        meta,images=paired.material(source[x['uid']])
        assert all(x[k]==v for k,v in meta.items())
        assert digest(paired.encode(paired.packet(images)))==x['request_sha']
        new,single=last(meta,images)
        payload=paired.encode(paired.packet(single))
        rows.append(dict(x,views=1,reference_index=n,reference_sha=x['request_sha'],
                         reference_images=x['images'],images=new['images'],
                         request_sha=digest(payload)))
        time.sleep(.04)
    assert len(rows)==len(set(x['uid'] for x in rows))==14
    return dict(prev,rows=rows,reference=PLAN_HASH,reference_commit=prev['commit'],
                transform='unmodified original second image alone, renumbered view 1')


def main(folder,run):
    import fcntl
    if folder.parent!=ROOT or not folder.name.startswith('ch4_dispute_terminal_'):
        raise ValueError('dedicated run required')
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if not run:
        p=plan()
        folder.mkdir()
        paired.save(folder/'plan.json',dict(p,commit=head))
        print('ready',len(p['rows']))
        return
    with (folder/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=read(folder/'plan.json')
        assert p['commit']==head and p['reference']==PLAN_HASH
        assert int(os.environ['OMP_NUM_THREADS'])==p['threads']
        paired.infer(folder,prepare)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('folder',type=Path)
    args.add_argument('--run',action='store_true')
    opt=args.parse_args()
    main(opt.folder.resolve(),opt.run)
