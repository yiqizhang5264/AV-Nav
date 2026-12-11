"""Apply the existing frozen image decoder to every ordinary step of the blind 20 trajectories."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines()]


def summarize(steps, loops):
    by_t = {row['policy_step']: row for row in steps}
    reversals = []
    for t, row in by_t.items():
        before = by_t.get(t - 1)
        after = by_t.get(t + 1)
        if before is None or after is None or {before['action'], row['action']} != {2, 3}:
            continue
        anchors = [p['ring']['center'] if p.get('ring') and p['ring']['verified'] else None
                   for p in (before, row, after)]
        known = all(a is not None for a in anchors)
        reversals.append(dict(first=t-1, second=t, anchors=anchors,
                              displacement_m=math.dist(before['xyz'], after['xyz']),
                              rotation_closure_deg=abs((after['heading']-before['heading']+180)%360-180),
                              selected_ring='unknown' if not known else
                              'stable' if max(math.dist(anchors[0], a) for a in anchors[1:]) <= 7 else 'changed'))
    events = loops(steps)
    for event in events:
        path = [by_t[t] for t in range(event['start'], event['end']+1)]
        event['native_path_m'] = sum(math.dist(a['xyz'], b['xyz']) for a, b in zip(path, path[1:]))
        event['actual_body_stall'] = event['opposed_turns'] and event['native_path_m'] <= .25 + 1e-5
    changes, station = [], []
    for t, row in by_t.items():
        prev = by_t.get(t-1)
        if prev is not None and all(p.get('ring') and p['ring']['verified'] for p in (prev,row)):
            changes.append(math.dist(prev['ring']['center'],row['ring']['center'])/20)
        ring, body = row.get('ring'), row.get('body')
        if ring and ring['verified'] and body and row.get('planned') is not None:
            dist = math.dist(ring['center'], body['uv'])/20
            if dist <= .5:
                station.append(dict(t=t, distance_m=dist,
                                    yaw_gap=abs((row['planned']-body['yaw']+180)%360-180)))
    return dict(ordinary=len(steps),verified_ring=sum(bool(p.get('ring') and p['ring']['verified']) for p in steps),
                verified_body=sum(p.get('body') is not None for p in steps),
                planned=sum(p.get('planned') is not None for p in steps),consecutive_ring_pairs=len(changes),
                consecutive_switches_035m=sum(d>.35+1e-6 for d in changes),reversals=reversals,
                returns=events,near_station=station)


def run(a):
    sys.path.insert(0,str(a.decoder))
    from frontier_blind_audit import extract
    from frontier_returns import loops
    import cv2
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    if sha(a.manifest)!='3da4577909f1f88e3bdc06aec5038af038b3182da6c27a8273311ea5e6e74934':
        raise ValueError('Blind manifest changed')
    decoder_files={n:sha(a.decoder/n) for n in ('frontier_blind_audit.py','frontier_pose_pair.py','frontier_returns.py')}
    if decoder_files['frontier_blind_audit.py']!='314eb7d3aa0020d9d0ffcd1f30aa4f8fcddd8f2eb3f1fe9d16ac1565258e8ebb':
        raise ValueError('Original template implementation changed')
    protocol=dict(manifest=str(a.manifest),sha=sha(a.manifest),decoder=decoder_files,script=sha(Path(__file__)),
                  scope='All original ordinary explore steps, pre-action geometry. No terminal labels used.',
                  rule='Published dual heatmap marker and planned glyph decoder. Native geometric trace measures translation. Returns require continuous verified observations.',
                  interpretation='The yellow rendered spatial selection does not identify runner-up frontier scores or prove a planner-induced reversal. Planned bearing is a four-angle decoded proposal, not an observation command.')
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    episodes=[]
    for ep in json.loads(a.manifest.read_bytes())['entries']:
        for name, field in [('poses_jsonl','poses_sha256'),('actions_jsonl','action_records_sha256'),('image_frame_manifest','image_manifest_sha256')]:
            if sha(Path(ep[name]))!=ep[field]:
                raise ValueError((ep['uid'],name))
        actions, poses, frames=map(rows,[ep[k] for k in ('actions_jsonl','poses_jsonl','image_frame_manifest')])
        steps=[]
        for act,p,f in zip(actions,poses,frames):
            t=act['t']
            if t!=p['t'] or t!=f['t']:raise ValueError((ep['uid'],t))
            if act['mode']!='explore':continue
            file=Path(ep['image_dir'])/f'{t}.jpg'
            if sha(file)!=f['sha256']:raise ValueError((ep['uid'],t,'image'))
            steps.append(dict(policy_step=t,action=act['action'],mode=act['mode'],stdout_lf=act['stdout_lf'],
                              xyz=p['xyz'],heading=math.degrees(p['compass_radians']),sha=f['sha256'],**extract(file)))
        data=dict(uid=ep['uid'],**summarize(steps,loops))
        episodes.append(data)
        with (a.out/'windows.jsonl').open('a') as w:
            w.write(json.dumps(dict(uid=ep['uid'],steps=steps))+'\n')
        with (a.out/'episodes.jsonl').open('a') as w:w.write(json.dumps(data)+'\n')
    totals={k:sum(e[k] for e in episodes) for k in ['ordinary','verified_ring','verified_body','planned','consecutive_ring_pairs','consecutive_switches_035m']}
    totals['reversal_class']=dict(Counter(r['selected_ring'] for e in episodes for r in e['reversals']))
    totals['returns']=dict(Counter(x['type'] for e in episodes for x in e['returns']))
    totals['returns_with_opposed_turns_and_quarter_m_path']=dict(Counter(x['type'] for e in episodes for x in e['returns'] if x['actual_body_stall']))
    totals['episodes_with_stalled_returns']=[e['uid'] for e in episodes if any(x['actual_body_stall'] for x in e['returns'])]
    (a.out/'summary.json').write_text(json.dumps(dict(episodes=len(episodes),totals=totals),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifest','decoder','out']:p.add_argument(name,type=Path)
    run(p.parse_args())
