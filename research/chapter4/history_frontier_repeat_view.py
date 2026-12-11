"""Identify repeated camera evidence and selected spatial targets on the same blind native trajectories."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def load(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(frontiers,observations,out):
    context=load(frontiers/'context.json')
    catalog={e['uid']:e for e in context['per_episode']}
    history=rows(frontiers/'windows.jsonl')
    result=[]
    for e in history:
        uid=e['uid']; name=uid.replace(':','_')
        f=observations/name/'trajectory.json'; source=load(f)
        obs=source['observations'] if e['steps'] else {}
        spans=catalog[uid]['stalled_intervals']; previous={}; repeated=[]
        for r in e['steps']:
            t=r['policy_step']; frame=obs[str(t)]
            if frame['jpeg_sha']!=r['sha']:raise ValueError((uid,t,'mismatched original collage'))
            sig=(frame['rgb_sha'],frame['depth_sha'])
            prior=previous.get(sig)
            if prior:
                u,p,f0=prior
                linked=r['xyz']==p['xyz'] and abs((r['heading']-p['heading']+180)%360-180)<=1e-3
                orientation=abs(sum(a*b for a,b in zip(frame['camera']['q'],f0['camera']['q'])))
                same_camera=math.dist(f0['camera']['xyz'],frame['camera']['xyz'])<1e-5 and abs(1.-orientation)<1e-5
                if same_camera:
                    if not linked:
                        # Compare coordinates with a tolerance to ignore last-bit accumulation.
                        linked=math.dist(p['xyz'],r['xyz'])<=1e-5 and abs((r['heading']-p['heading']+180)%360-180)<=1e-3
                both=all(x.get('ring') and x['ring']['verified'] for x in (p,r))
                m=math.dist(p['ring']['center'],r['ring']['center'])/20 if both else None
                in_span=[(x['t0'],x['t1']) for x in spans if x['t0']<=u<t<=x['t1']]
                if linked and same_camera:
                    repeated.append(dict(previous_t=u,t=t,gap=t-u,target_displacement_m=m,
                         identical_detector_output=frame['detections']==f0['detections'],has_raw_boxes=bool(frame['detections']),
                         planned_at_previous=p.get('planned'),planned_now=r.get('planned'),in_stall=in_span,
                         rgb_sha=sig[0],depth_sha=sig[1]))
            previous[sig]=(t,r,frame)
        result.append(dict(uid=uid,success=catalog[uid]['success'],ordinary=len(e['steps']),num_unique_rgbd=len(previous),same_views=repeated,source_sha=sha(f)))
    def summary(repeated):
        known=[r for r in repeated if r['target_displacement_m'] is not None]
        return dict(repeated_use=len(repeated),verified_ring=len(known),changed_station=sum(r['target_displacement_m']>.35+1e-6 for r in known),
                    large_shift=sum(r['target_displacement_m']>=1 for r in known),
                    changed_planned_yaw=sum(r['planned_at_previous']!=r['planned_now'] for r in known if r['planned_at_previous'] is not None and r['planned_now'] is not None),
                    comparable_yaws=sum(r['planned_at_previous'] is not None and r['planned_now'] is not None for r in known),
                    identical_detector_output=sum(r['identical_detector_output'] for r in repeated),cue_reuses=sum(r['has_raw_boxes'] for r in repeated))
    all_repeats=[r for e in result for r in e['same_views']]
    groups=dict(all=summary(all_repeats),within_12_steps=summary([r for r in all_repeats if r['gap']<=12]),
                within_strict_stall=summary([r for r in all_repeats if r['in_stall']]))
    with out.open('x') as f:
        json.dump(dict(sources={str(p):sha(p) for p in [frontiers/'windows.jsonl',frontiers/'context.json',Path(__file__)]},
                       linkage='Exact RGB plus native depth hash, native XYZ and angles at 1e-5 m / 1e-3 degree, matching rendered camera position/quaternion; previous occurrence within the same episode.',
                       groups=groups,rows=result),f,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['frontiers','observations','out']:parser.add_argument(n,type=Path)
    a=parser.parse_args();run(a.frontiers,a.observations,a.out)
