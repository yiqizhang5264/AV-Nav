"""Recover measured elevation and certified level-route witnesses at every original staircase entry."""
import csv
import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import stair_arbitration_census as census


def route_witness(hs, finder, start, ends):
    delta = ends[:, 1] - start[1]
    same = ends[np.abs(delta) <= .5]
    ordered = np.argsort(np.linalg.norm(same-start, axis=1), kind="stable")
    tested = 0
    witness = None
    for index in ordered[:8]:
        target = same[index]
        query = hs.ShortestPath()
        query.requested_start, query.requested_end = start, target
        tested += 1
        if not finder.find_path(query):
            continue
        points = np.asarray(query.points)
        if (not len(points) or not np.isfinite(points).all() or
                np.linalg.norm(points[0]-start) >= .1 or np.linalg.norm(points[-1]-target) >= .1):
            continue
        dy = float(np.max(np.abs(points[:, 1]-start[1])))
        if dy <= .5:
            witness = dict(end=target.tolist(), length=float(query.geodesic_distance),
                           max_abs_height_m=dy, waypoints=points.tolist())
            break
    # All supplied legal views, including unreachable ones. This is a sufficient separation certificate.
    return dict(all_legal_min_abs_dy=float(np.min(np.abs(delta))), closest_vertical_offset_signed=float(delta[np.argmin(np.abs(delta))]),
                enumerated_legal=int(len(ends)),near_level_views=int(len(same)),tested=tested,
                level_path=witness)


def main(out, directory):
    import habitat_sim as hs
    import replay_full_opportunities as hist
    out.mkdir(exist_ok=False)
    events=census.read_lines(directory/'events.jsonl')
    matches=census.read_lines(directory/'matches.jsonl')
    specs=defaultdict(dict)
    for e in events:
        specs[e['uid']][e['t']]=dict(end=e['end'],role='stair',direct=e['previous']=='navigate',success=e['success'])
    for e in matches:
        for match in e['controls'].values():
            if match:
                specs[match['uid']].setdefault(match['t'],dict(end=match['t'],role='continue',direct=False,success=match['success']))
    census.save(out/'registration.json',dict(code=census.sha(Path(__file__)),events_sha=census.sha(directory/'events.jsonl'),
        controls_sha=census.sha(directory/'matches.jsonl'),backend_sha=census.sha(Path(hist.__file__)),
        rule='Every staircase entry and every registered matched continuation. Recover native pre/post XYZ; require all per-step geodesic distances, total original path length and start pose to reproduce. Report an actual completed level-route witness only for a valid original navmesh path whose every path vertex lies within 0.5 m vertically and endpoints are within 0.1 m of agent and official viewpoint. Try closest eight official endpoints within 0.5 m by Euclidean distance. If every official endpoint, including inaccessible ones, differs vertically by at least threshold, any successful approach must change elevation (with 0.1 m STOP allowance). All other routes unresolved. Record sensitivity margins .75/1/1.5 m; preserve actual geometric crossings and success independently.'))
    with (census.ROOT/'data/episode_master_index.csv').open(encoding='utf-8-sig') as f:
        master={e['episode_uid']:e for e in csv.DictReader(f) if e['episode_uid'] in specs}
    scenes=sorted(master,key=lambda uid:(master[uid]['dataset_scene_path'],master[uid]['source_root'],uid))
    geo={e['episode_uid']:e for e in census.read_lines(census.ROOT/'diagnostics/full_opportunities_01/episodes.jsonl') if e['episode_uid'] in master}
    actions={}
    with gzip.open(census.ROOT/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line)
            if r['episode_uid'] in specs:actions[r['episode_uid']]=[z['action'] for z in r['rows']]
    cache=hist.EngineCache(hs);totals=Counter()
    try:
        with (out/'observations.jsonl').open('x') as f:
            for uid in scenes:
                m,q=master[uid],geo[uid]
                run,flat,block=hist.run_config(Path(m['provenance_path']).with_name('stderr.log'))
                ep,mesh,key,groups,dataset_sha=hist.geometry.episode_geometry(m,run)
                en=cache.get(m,ep,mesh,run,flat,block['extracted_block_sha256'])
                if max(hist.check_start(en,ep))>1e-5:raise ValueError('Start pose differs '+uid)
                ends=np.concatenate([g[2] for g in groups]);cmd=actions[uid]
                if hashlib.sha256(bytes(cmd)).hexdigest()!=q['actions_sha256']:raise ValueError('Action sequence differs '+uid)
                positions,ds=hist.measure_motion(hs,en,cmd,ends)
                divergence=float(np.max(np.abs(np.array(q['cached_distance_trace_m'])-ds)))
                length=sum(float(np.linalg.norm(b-a)) for a,b in zip(positions,positions[1:]))
                if divergence>.01 or abs(length-q['replay_path_length_m'])>.001:
                    raise ValueError('Physical geometry differs '+uid)
                for t,role in sorted(specs[uid].items()):
                    i=role['end']+1
                    a,b=positions[t],positions[i]
                    heights=positions[t:i+1,1]
                    z=dict(uid=uid,t=t,**role, start=a.tolist(),final=b.tolist(),measured_delta_m=float(b[1]-a[1]),
                           measured_span_m=float(np.ptp(heights)), official_distance_m=ds[t],geo_trace_max_error=divergence,
                           geometry=route_witness(hs,en.pathfinder,a,ends))
                    f.write(json.dumps(z,allow_nan=False)+'\n');totals[z['role']]+=1
                f.flush();totals['episodes']+=1
    finally:
        cache.close()
    census.save(out/'complete.json',dict(inputs=len(specs),counts=dict(totals)))


if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
    rt=json.loads((census.ROOT/'experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json').read_text())
    sys.path[:]=[str(census.ROOT/'scripts'), *filter(None,rt['paths'])]
    main(Path(sys.argv[1]),Path(sys.argv[2]))
