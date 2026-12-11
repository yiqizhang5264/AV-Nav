"""Bind decoded blind frontier events to native actions, trajectory headings, outcomes and detector cues."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def reads(p):
    return [json.loads(l) for l in p.read_bytes().splitlines()]


def angle(x):
    return (x+180)%360-180


def calculate(root, sources, coverage, out):
    traj={w['uid']:w['steps'] for w in reads(root/'windows.jsonl')}
    episodes=reads(root/'episodes.jsonl')
    headings={w['uid']:w for w in reads(coverage)}
    cues={w['uid']:w['src'] for w in json.loads(sources.read_bytes())['rows']}
    per=[]
    angles=collections.Counter()
    for e in episodes:
        uid=e['uid'];rows=traj[uid];canonical=headings[uid];signals=cues[uid]
        if canonical['explore_actions']!=len(rows):raise ValueError((uid,len(rows),canonical['explore_actions']))
        for x,y in zip(rows,rows[1:]):
            if y['policy_step']!=x['policy_step']+1 or not (x['body'] and y['body']):continue
            signal=(x['action'],round(angle(y['body']['yaw']-x['body']['yaw'])),
                    round(angle(y['heading']-x['heading'])))
            angles[signal]+=1
        selected=[r for r in e['returns'] if r['actual_body_stall']]
        spans=[]
        for v in sorted(selected,key=lambda v:(v['start'],v['end'])):
            if not spans or v['start']>spans[-1][1]:spans.append([v['start'],v['end']])
            else:spans[-1][1]=max(spans[-1][1],v['end'])
        intervals=[]
        for lo,hi in spans:
            direct=[s for s in signals if lo<=s['t']<=hi]
            nearby=[s for s in signals if lo-6<=s['t']<=hi+6]
            intervals.append(dict(t0=lo,t1=hi,frames=hi-lo+1,overlap_cues=direct,within_six_steps=nearby))
        stations=e['near_station']
        opposed=collections.Counter(r['selected_ring'] for r in e['reversals'])
        per.append(dict(uid=uid,success=canonical['success'],ordinary=len(rows),cue_frames=len(signals),
                        stalled_intervals=intervals,opposed_reversals=dict(opposed),
                        within_half_m_and_yaw_decoded=len(stations),aligned_nearby=sum(x['yaw_gap']<=30 for x in stations),
                        near_station_hist=dict(collections.Counter(x['yaw_gap'] for x in stations)),
                        any_stalled_return=bool(selected),all_return_events=len(e['returns'])))
    def aggregate(group):
        spans=[v for p in group for v in p['stalled_intervals']]
        return dict(episodes=len(group),ordinary=sum(p['ordinary'] for p in group),
                    episodes_with_stall=sum(p['any_stalled_return'] for p in group),
                    separated_spans=len(spans),stall_span_frames=sum(v['frames'] for v in spans),
                    spans_with_cues=sum(bool(v['overlap_cues']) for v in spans),
                    spans_with_nearby_cues=sum(bool(v['within_six_steps']) for v in spans),
                    cue_frames=sum(p['cue_frames'] for p in group),
                    within_half_m_and_yaw_decoded=sum(p['within_half_m_and_yaw_decoded'] for p in group),
                    aligned_nearby=sum(p['aligned_nearby'] for p in group))
    cohorts={'all20':per,'independent19':[p for p in per if p['uid']!='TEEsavR23oF:0'],
             'historical_success':[p for p in per if p['success']], 'historical_failure':[p for p in per if not p['success']]}
    sources=[root/'windows.jsonl',root/'episodes.jsonl',sources,coverage,Path(__file__)]
    report=dict(input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                per_episode=per,groups={k:aggregate(v) for k,v in cohorts.items()},
                adjacent_yaw_change=[dict(action=k[0],image_angle_deg=k[1],native_compass_change_deg=k[2],pairs=v) for k,v in sorted(angles.items())],
                note='Final status is the original endpoint. +/-6 includes ordinary detector measurements only, not targets never detected. Neighboring spans only merge when they overlap at one or more observed steps.')
    with out.open('x') as f:json.dump(report,f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['root','sources','coverage','out']:p.add_argument(n,type=Path)
    a=p.parse_args();calculate(a.root,a.sources,a.coverage,a.out)
