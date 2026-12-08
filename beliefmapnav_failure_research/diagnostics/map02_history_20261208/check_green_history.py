"""Match original panel-02 green paths against earlier episodes from both workers."""
import argparse
import csv
import json
from pathlib import Path
import re

import cv2
import numpy as np


CASES = {'qyAac8rV8Zk:90': 202, 'DYehNKdT76V:26': 266}
STEP = re.compile(r'Step: (\d+) \| Mode: (\w+) \| Action: (\d+)')


def green_mask(path):
    image = cv2.imread(str(path))
    # Both archived layouts have RGB followed by the 1000-square obstacle panel.
    if image is None or image.shape[:2] not in ((1000, 7733), (1000, 2333)):
        raise ValueError(f'Unexpected panel layout at {path}')
    b, g, r = cv2.split(image[:, 1333:2333])
    return (g > 180) & (b < 95) & (r < 95)


def earlier_frames(rows, case):
    earlier = sorted((r for r in rows if r['stdout_path'] == case['stdout_path'] and
                      int(r['stdout_start_line']) < int(case['stdout_start_line'])),
                     key=lambda r: int(r['stdout_start_line']))
    samples = {r['episode_uid']: {int(r['last_policy_step'])} for r in earlier}
    with Path(case['stdout_path']).open() as stream:
        i = 0
        for number, line in enumerate(stream, 1):
            while i < len(earlier) and number > int(earlier[i]['stdout_stats_line']):
                i += 1
            if i >= len(earlier):
                break
            row = earlier[i]
            if number < int(row['stdout_start_line']):
                continue
            m = STEP.search(line)
            if m:
                t, mode = int(m[1]), m[2]
                if mode == 'climb_stair_initialize' or (t > 12 and mode == 'initialize' and last_mode != 'initialize'):
                    samples[row['episode_uid']].update(range(max(0,t-1), min(t+2,int(row['last_policy_step'])+1)))
                last_mode = mode
    return [(r,t) for r in earlier for t in sorted(samples[r['episode_uid']])]


def main(index, output):
    cv2.setNumThreads(1)
    with index.open() as f:
        rows = list(csv.DictReader(f))
    lookup = {r['episode_uid']: r for r in rows}
    gated = {}
    for uid, t in CASES.items():
        directory = Path(lookup[uid]['image_dir'])
        before = green_mask(directory/f'{t-1}.jpg')
        target = green_mask(directory/f'{t}.jpg')
        old_near = cv2.dilate(before.astype(np.uint8), np.ones((11,11),np.uint8)).astype(bool)
        novel = target & ~old_near
        gated[uid] = dict(target=target,novel=novel,goal_pixels=int(target.sum()),
                          novel_pixels=int(novel.sum()),before_pixels=int(before.sum()),matches=[])
    for owner in CASES:
        samples = earlier_frames(rows, lookup[owner])
        for row, t in samples:
            path=Path(row['image_dir']) / f'{t}.jpg'
            mask = green_mask(path)
            pixels=int(mask.sum())
            for uid, data in gated.items():
                target = data['target']
                both=int(np.count_nonzero(mask & target))
                novel_hits=int(np.count_nonzero(mask & data['novel']))
                data['matches'].append(dict(worker_of=owner,uid=row['episode_uid'],frame=t,path=str(path),
                    pixels=pixels,intersection=both,coverage=both/data['goal_pixels'],
                    precision=both/pixels if pixels else 0.,iou=both/(pixels+data['goal_pixels']-both),
                    coverage_outside_old_path=novel_hits/data['novel_pixels']))
        print(owner,len(samples),flush=True)
    output.mkdir(parents=True,exist_ok=False)
    for uid,data in gated.items():
        data.pop('target'); data.pop('novel')
        data['matches'].sort(key=lambda x:x['iou'],reverse=True)
        data['uid']=uid;data['fork_t']=CASES[uid]
        with (output/(uid.replace(':','_')+'.json')).open('x') as f:
            json.dump(data,f,ensure_ascii=False)
        for same in (True,False):
            chosen=next(m for m in data['matches'] if (m['worker_of']==uid)==same)
            print(uid,'same_worker',same,chosen['uid'],chosen['frame'],chosen['iou'],chosen['coverage_outside_old_path'])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('index',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();main(a.index,a.out)
