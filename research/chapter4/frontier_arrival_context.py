"""Summarize observed arrival intervals and any actual same-position, same-pitch alternative from the archived route."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines()]


def quality(obs):
    dets=obs['detections']
    return dict(boxes=len(dets),top_score=max((d['confidence'] for d in dets),default=None),
                top_role=obs.get('top_role'),top_id=obs.get('top_sid'),rgb_sha=obs['rgb_sha'])


def context(archive,measure,all_cameras,out):
    recorded=read(measure)
    actions={e['uid']:{a['policy_step']:a for a in e['steps']} for e in rows(archive/'windows.jsonl')}
    prior={e['uid']:e for e in read(archive/'context.json')['per_episode']}
    coverage=Counter()
    runs=[]
    for rec in recorded['episodes']:
        coverage.update(rec['counts'])
        uid=rec['uid']
        obs=read(all_cameras/uid.replace(':','_')/'trajectory.json').get('observations',{})
        events=rec['near'];all_steps=actions[uid]
        for gate in [.43,.50,.57]:
            intervals=[]
            for e in events:
                if e['distance_m']>gate+1e-9:continue
                if not intervals or e['t']!=intervals[-1][-1]['t']+1 or math.dist(e['xy'],intervals[-1][0]['xy'])>.35:
                    intervals.append([])
                intervals[-1].append(e)
            for near in intervals:
                first=near[0];t=first['t'];state=all_steps[t];source=obs[str(t)]
                target_yaw,cam=first['current_best_yaw'],source['camera']
                matches=[]
                for j in range(max(0,t-6),t+7):
                    if j==t or str(j) not in obs or j not in all_steps:continue
                    x=all_steps[j];c=obs[str(j)]['camera']
                    if (math.dist(state['xyz'],x['xyz'])<=1e-5 and
                            math.dist(cam['xyz'],c['xyz'])<=1e-5 and abs(cam['pitch']-c['pitch'])<=1e-5 and
                            x['body'] and x['body']['yaw']==target_yaw):
                        matches.append(j)
                best=min(matches,key=lambda j:(abs(j-t),j)) if matches else None
                runs.append(dict(uid=uid,success=prior[uid]['success'],threshold=gate,first=t,last=near[-1]['t'],
                           first_gap_deg=first['error_deg'],minimum_gap_to_current_deg=min(x['error_deg'] for x in near),
                           reaches_initial_bearing=any(x['body']['yaw']==target_yaw for x in near),frames=len(near),
                           first_view=quality(source),alternative_t=best,alternative=quality(obs[str(best)]) if best is not None else None))
    def aggregate(group):
        valid=[r for r in group if r['alternative'] is not None and r['first_gap_deg']>30]
        return dict(observed_intervals=len(group),episodes=len({r['uid'] for r in group}),
                aligned_first_within_30=sum(r['first_gap_deg']<=30 for r in group),
                aligned_during_interval=sum(r['minimum_gap_to_current_deg']<=30 for r in group),
                exact_initial_bearing_anytime_within_interval=sum(r['reaches_initial_bearing'] for r in group),
                first_gap_hist=dict(Counter(r['first_gap_deg'] for r in group)),proper_alternative_same_pose=len(valid),
                alternate_has_detector_box=sum(r['alternative']['boxes']>0 for r in valid),
                first_has_detector_box_in_same_pairs=sum(r['first_view']['boxes']>0 for r in valid))
    summary={}
    for gate in [.43,.50,.57]:
        g=[r for r in runs if r['threshold']==gate]
        summary[str(gate)]={k:aggregate(v) for k,v in [('all',g),('successful',[r for r in g if r['success']]),('failed',[r for r in g if not r['success']])]}
    with out.open('x') as f:
        json.dump(dict(coverage=dict(coverage),summary=summary,intervals=runs,
            controls=recorded['control_sha'],measure_sha=hashlib.sha256(measure.read_bytes()).hexdigest(),
            note='Visible episodes of near-station occupancy, not all physical arrivals. Current and initial target headings may differ. Re-observed alternative requires same native body origin, same physical camera origin, same pitch and decoded exact planned yaw within 6 ordinary route time steps of the source; no alternative view imputed.'),f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['archive','measurement','cameras','out']:p.add_argument(name,type=Path)
    a=p.parse_args();context(a.archive,a.measurement,a.cameras,a.out)
