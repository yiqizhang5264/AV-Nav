"""Recompute the last bounding-box gate after a real final_geometry_reject.

Run on immutable, completed outputs. Never changes the selected views, retries a
decision, calls the semantic verifier or reads simulator labels during control.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import ch4_trip_geometry as geometry


def projections(run, sem):
    data = json.loads(sem.read_bytes())
    rows = {r['t']: r for r in data['rows']}
    events = [json.loads(line) for line in (run/'active/events.jsonl').read_bytes().splitlines()]
    if not data['reference_only'] or not data['exit_code'] == 0:
        raise ValueError('expected independent audit of completed trajectory')
    import hashlib
    for key in ('prefix.jsonl', 'active/events.jsonl'):
        matches = [d for k,d in data['inputs'].items() if k.replace(chr(92),'/').endswith('/'+key)]
        if matches != [hashlib.sha256((run/key).read_bytes()).hexdigest()]:
            raise ValueError('mismatched audit')
    records = []
    views, fits = [], {}
    for ev in events:
        t = ev['t']
        tag = ev['event']
        if tag == 'signal' and ev['info'].get('folder'):
            folder = Path(ev['info']['folder']).name
            focal = json.loads((run/'active/signal'/folder/'geometry.json').read_bytes())['focal']
        if tag == 'round':
            views, fits = [], {}
        if tag == 'envelope' and ev.get('geometry'):
            fits[t] = dict(ev['geometry'],focal=focal)
        if tag == 'exposure' and ev['check']['valid'] and ev['projected']:
            views.append(ev)
        if tag != 'return_to_native' or ev['reason'] != 'final_geometry_reject':
            continue
        # Refuse to guess a stale envelope. The last projection must reproduce
        # the logged final station at subpixel tolerance before testing old ones.
        if t not in fits or not views or views[-1]['t'] != t:
            raise ValueError('no recorded final fit at the last exposure')
        result = []
        for shot in views:
            u = shot['t']
            row = rows[u]
            if not row['rgb_exact']:
                raise ValueError('audit mismatch')
            proj = shot['projected']
            def test(g):
                args = g,np.array(shot['actual']),proj['yaw'],proj['pitch']
                x,y,z = geometry.project(geometry.corners(g),*args)
                return dict(bbox=[float(x.min()),float(y.min()),float(x.max()),float(y.max())],
                            depth=[float(z.min()),float(z.max())],valid=bool(geometry.frame(*args)))
            history = {i:test(g) for i,g in fits.items() if i>=u}
            if u in history and not np.allclose(proj['bbox'],history[u]['bbox'],atol=1.e-6,rtol=0):
                raise ValueError('reprojection differs from original')
            result.append(dict(t=u,slot=shot['slot'],photo=shot['name'],initial=proj['bbox'],
                               refits=history,final=history[t],instances=row['goal_instances'],
                               detections=row['raw_boxes']))
        invalid = [v['t'] for v in result if not v['final']['valid']]
        if not invalid:
            raise ValueError('reject not reproduced')
        records.append(dict(t=t,invalid=invalid,views=result))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['run','sem','out']:
        parser.add_argument(name,type=Path)
    p = parser.parse_args()
    result = projections(p.run,p.sem)
    with p.out.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    for r in result:
        print('gate',r['t'],'invalid',r['invalid'])
        for view in r['views']:
            print(view['t'],view['slot'],np.round(view['final']['bbox'],3),view['instances'])
