"""Recover planned and executed bearings from the deployed renderer and archived scans."""
import argparse
import functools
import gzip
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


# Independently transcribed yellow frontier anchors from the frozen original image review.
ANCHORS = {
    'qyAac8rV8Zk:93': (137, 618, 472), 'TEEsavR23oF:33': (96, 478, 386),
    'mv2HUxq3B53:75': (132, 431, 435), '4ok3usBNeis:88': (172, 509, 438),
    'DYehNKdT76V:68': (85, 613, 564), 'Nfvxx8J5NCo:73': (241, 852, 498),
}


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def angle_error(a, b):
    return abs((a - b + 180) % 360 - 180)


@functools.lru_cache(maxsize=2)
def glyphs(kind):
    """Include the subpixel integer-rounding variants of the original OpenCV glyph."""
    angles = range(0, 360, 90 if kind == 'frontier' else 30)
    color = np.array([255, 0, 0] if kind == 'frontier' else [255, 192, 15])
    templates = []
    radius = 7
    yy, xx = np.mgrid[-radius:radius+1,-radius:radius+1]
    inner = xx**2 + yy**2 <= radius**2
    for angle in angles:
        seen = set()
        for offset in [-0.001, 0, 0.001]:
            a = math.radians(angle + offset)
            end = (math.floor(100 - 10 * math.sin(a)) - 100,
                   math.floor(100 - 10 * math.cos(a)) - 100)
            if end in seen:
                continue
            seen.add(end)
            pixels = np.ones((31,31,3), 'uint8') * color.astype('uint8')
            cv2.line(pixels, (15,15), (15 + end[0],15 + end[1]), (0,0,0), 3)
            templates.append((angle, pixels[15-radius:16+radius,15-radius:16+radius][inner]))
    return inner, [t[0] for t in templates], np.stack([t[1] for t in templates]).astype(np.float32)


def decode(panel, guesses, kind):
    if not guesses:
        return None
    inner, angles, templates = glyphs(kind)
    best = {}
    for x,y in guesses:
        if not (7 <= x < panel.shape[1]-7 and 7 <= y < panel.shape[0]-7):
            continue
        obs = panel[y-7:y+8,x-7:x+8][inner].astype(np.float32)
        errors = np.mean(np.abs(templates-obs), axis=(1,2))/255
        for a,e in zip(angles, errors):
            candidate = (float(e),int(x),int(y))
            if a not in best or candidate < best[a]:
                best[a] = candidate
    rank = sorted((e,a,x,y) for a,(e,x,y) in best.items()); e,a,x,y=rank[0]
    margin = rank[1][0]-e
    return dict(degrees=a, center=[x,y], error=e, margin=margin, verified=e<0.115 and margin>0.008)


def nearby(x,y,r):
    return [(x+u,y+v) for u in range(-r,r+1) for v in range(-r,r+1)]


def agent(panel):
    color = cv2.inRange(panel, (222,162,0), (255,222,45))
    _,_,stats,_ = cv2.connectedComponentsWithStats(color, 8)
    seeds = []
    for x,y,w,h,n in stats[1:]:
        if 8<=w<=22 and 8<=h<=22 and 45<=n<=210:
            seeds.extend(nearby(int(x+w//2),int(y+h//2),3))
    return decode(panel, seeds, 'agent')


def views(frame, uv=None):
    image=cv2.imread(str(frame))
    if image is None or image.shape != (1000,7733,3):
        return None, None
    a=agent(image[:,2333:3333]); b=agent(image[:,3383:4383]); body=None
    if a and b and a['verified'] and b['verified'] and a['degrees']==b['degrees'] and math.dist(a['center'],b['center'])<=1.5:
        body=dict(score=a,uncertainty=b)
    proposal = None if uv is None else decode(image[:,4433:5433], nearby(*uv,1), 'frontier')
    return body, proposal


def natural(root):
    historical=root/'diagnostics/stage_c_frontier_visual_02/panels.json'
    timeline=root/'diagnostics/module_events_02/timeline.jsonl.gz'
    modes={}
    with gzip.open(timeline,'rt') as stream:
        for line in stream:
            item=json.loads(line)
            if item['episode_uid'] in ANCHORS:
                modes[item['episode_uid']]={r['policy_step']:r for r in item['rows']}
    rows=[]
    for rec in read_json(historical):
        uid=rec['episode_uid']; t,x,y=ANCHORS[uid]; p=Path(rec['original']); assert rec['step']==t and sha(p)==rec['sha256']
        result=dict(uid=uid,outcome=rec['side'],t=t,source=str(p),sha256=rec['sha256'],target_uv=[x,y],follow=[])
        for step in range(t,t+25):
            if step not in modes[uid] or not (p.parent/f'{step}.jpg').is_file():break
            m=modes[uid][step]; body,proposal=views(p.parent/f'{step}.jpg',(x,y) if step==t else None)
            if step==t:result['planned']=proposal
            row=dict(step=step,mode=m['mode'],action=m['action'],body=body)
            if body and result['planned'] and result['planned']['verified']:
                row['distance_m']=math.dist(body['score']['center'],(x,y))/20
                row['heading_gap_degrees']=angle_error(body['score']['degrees'],result['planned']['degrees'])
            result['follow'].append(row)
            if m['mode']!='explore':break
        rows.append(result)
    return rows


def scan_pairs(root):
    exp=root/'experiments'; detections=exp/'room_route_yaw_detect_01/detections.json'
    hits={r['stem']:r for r in read_json(detections)['rows']}; rows=[]
    for n in [50,91]:
        f=f'p53SfW6mjZe_{n}.json'; route_path=exp/'room_route_fixed_pointnav_01'/f; scan_path=exp/'room_route_yaw_scan_01'/f; oracle_path=exp/'room_route_oracle_01'/f
        route,scan,oracle=map(read_json,(route_path,scan_path,oracle_path)); p=Path(route['source']); assert sha(p)==route['image_sha'] and sha(route_path)==scan['source_sha256']; assert route['photo_gate'] and route['unique_frame'] and route['end']=='frontier_within_0.5m'
        uv,= [k['uv'] for k in oracle['rings'] if np.allclose(k['xy'],route['target_xy'],atol=.005)]; body,goal=views(p,uv); assert goal['verified']
        angles=[]
        for v in scan['rows']:
            det=hits[v['stem']];assert det['gt_pixels']==v['pixels'] and abs(v['body_shift_m'])<.001
            angles.append(dict(k=v['k'],degrees=round(math.degrees(v['heading']))%360, legal_pixels=v['pixels'],retained=len(det['retained']),stem=v['stem']))
        arrival=angles[0]; targeted=min(angles,key=lambda e:angle_error(e['degrees'],goal['degrees'])); assert angle_error(targeted['degrees'],goal['degrees'])<=1
        opposite=angles[(-targeted['k'])%12]; cost=min(targeted['k'],12-targeted['k']); margin=route['initial_frontier_m']-route['final_frontier_m']
        rows.append(dict(uid=route['uid'],anchor_t=route['t'],arrive_t=route['end_step'],initial_m=route['initial_frontier_m'],remaining_m=route['final_frontier_m'],closed_m=margin,pointnav_path_m=route['path_m'],target_uv=uv,planned=goal,saved_route_goal_xy=route['target_xy'],arrival=arrival,predicted=targeted,same_cost_opposite=opposite,shortest_turn_actions=cost,max_legal_pixels_any_view=max(q['legal_pixels'] for q in angles),scan=angles,files={str(q):sha(q) for q in (route_path,scan_path,oracle_path,detections,p)}))
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('output',type=Path); a=ap.parse_args()
    a.output.mkdir(exist_ok=False,parents=True); cv2.setNumThreads(1)
    (a.output/'scan_pairs.json').write_text(json.dumps(scan_pairs(a.root),indent=2))
    (a.output/'natural.json').write_text(json.dumps(natural(a.root),indent=2))


if __name__=='__main__':
    main()
