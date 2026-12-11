"""Native first registered-candidate opportunities following ordinary exploration actions."""
import argparse
import collections
import gzip
import json
from pathlib import Path

from frontier_pose_pair import sha


def window(rows):
    starts=None
    for i,r in enumerate(rows):
        if 'detected_candidate_print' in r['derived_signals']:
            return dict(state='marker_precedes_eligible_origin')
        if r['policy_step']>=12 and r['mode']=='explore' and r['action'] in (1,2,3):
            starts=i;break
    if starts is None:return dict(state='no_ordinary_origin')
    first=rows[starts]; future=rows[starts+1:starts+7]
    if any(r['policy_step']!=first['policy_step']+j for j,r in enumerate(future,1)):
        return dict(state='nonconsecutive_actions')
    result=dict(state='eligible',start_step=first['policy_step'],start_lf=first['action_line'],observed_future=len(future),next_action=first['action'],windows={})
    for h in (1,2,3,5,6):
        until=future[:h];hit=next((r for r in until if 'detected_candidate_print' in r['derived_signals']),None)
        prev=[first]+until[:-1] if hit is None else [first]+[r for r in until if r['policy_step']<hit['policy_step']]
        result['windows'][h]=dict(marker_step=hit['policy_step'] if hit else None,event_action_lf=hit['action_line'] if hit else None,all_preceding_mode_explore=all(r['mode']=='explore' for r in prev),terminal_before_horizon=len(until)<h and hit is None)
    return result


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('events',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False); e=a.events/'episodes.jsonl';t=a.events/'timeline.jsonl.gz'; names={x['episode_uid']:x for x in map(json.loads,e.read_text().splitlines())}; emitted=set(); counts=collections.Counter()
    with gzip.open(t,'rt') as inp,(a.out/'episodes.jsonl').open('x') as out:
        for line in inp:
            x=json.loads(line); uid=x['episode_uid']; assert uid not in emitted;emitted.add(uid); meta=names[uid];v=window(x['rows']); counts[(meta['success'],v['state'])]+=1
            out.write(json.dumps(dict(uid=uid,scene=meta['scene_id'],success=meta['success'],category=meta['target_category'],**v))+'\n')
    assert set(names)==emitted
    (a.out/'origin.json').write_text(json.dumps(dict(n=len(emitted),source_sha256={str(f):sha(f) for f in (t,e,a.events/'dictionary.json')},groups={str(k):n for k,n in counts.items()}),indent=2))


if __name__=='__main__':
    main()
