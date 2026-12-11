"""Count native frontier fallback decisions and bind every printed event to its actual action over all historical episodes."""
import argparse
from bisect import bisect_left
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path


SIG = {
    b'Suppressed cyclic frontier.':'rejected_cyclic_candidate',
    b'All frontiers are cyclic. Just choosing the closest one.':'all_cyclic',
    b'Might stop, change to move forward.':'pointnav_stop_replaced_by_forward',
    b'In all floors, no frontiers found during exploration, stopping.':'no_frontiers_all_floors',
    b'No frontiers found during exploration, stopping.':'no_frontiers_current_floor',
}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(root,out):
    out.mkdir(exist_ok=False)
    master=root/'data/episode_master_index.csv'
    tl=root/'diagnostics/module_events_02/timeline.jsonl.gz'
    with master.open() as f:index={s['episode_uid']:s for s in csv.DictReader(f)}
    if len(index)!=2000:raise ValueError('Unsealed population')
    timeline={};files=defaultdict(list)
    with gzip.open(tl,'rt') as f:
        for line in f:
            e=json.loads(line);uid=e['episode_uid'];m=index[uid]
            if uid in timeline or e['stdout_path']!=m['stdout_path']:raise ValueError(uid)
            acts=[(int(r['action_line']),r['mode'],int(r['action'])) for r in e['rows']]
            if len(acts)!=int(m['action_print_count']) or any(i!=r['policy_step'] for i,r in enumerate(e['rows'])):raise ValueError(uid)
            timeline[uid]=acts
            files[e['stdout_path']].append((int(m['stdout_start_line']),int(m['stdout_end_line']),uid))
    if set(timeline)!=set(index):raise ValueError('Missing episode logs')
    detail=defaultdict(list);sources={}
    for path,spans in files.items():
        spans.sort();h=hashlib.sha256();j=0
        if any(a[1]>=b[0] for a,b in zip(spans,spans[1:])):raise ValueError('Overlapping episode coverage')
        with Path(path).open('rb') as f:
            for n,line in enumerate(f,1):
                h.update(line)
                while j<len(spans) and n>spans[j][1]:j+=1
                if j==len(spans) or n<spans[j][0]:continue
                if not any(k in line for k in SIG):continue
                uid=spans[j][2];actions=timeline[uid]
                t=bisect_left(actions,(n,'',-1))
                if t>=len(actions):raise ValueError((uid,n,'event after last action'))
                action_line,mode,action=actions[t]
                for k,ev in SIG.items():
                    if k in line:
                        detail[uid].append(dict(t=t,event=ev,stdout_lf=n,returned_action=action,
                                                mode=mode,action_lf=action_line))
        sources[path]=h.hexdigest()
    rows=[]
    for uid,m in index.items():
        e=detail[uid];acts=timeline[uid];counts=Counter(v['event'] for v in e)
        step_counts={k:len({r['t'] for r in e if r['event']==k}) for k in SIG.values()}
        rows.append(dict(uid=uid,scene=m['scene_id'],target=m['target_category'],success=int(m['success']),
                         steps=len(acts),ordinary=sum(r[1]=='explore' for r in acts),events=dict(counts),affected_steps=step_counts,
                         first_fifty={k:sum(any(v['event']==k and v['t']==t for v in e) for t in {v['t'] for v in e if v['t']<50}) for k in SIG.values()},
                         stdout=m['stdout_path'],native=e))
    def reduce(group):
        return dict(episodes=len(group),steps=sum(e['steps'] for e in group),ordinary=sum(e['ordinary'] for e in group),
                    by_event={k:dict(printed_lines=sum(e['events'].get(k,0) for e in group),
                                  affected_steps=sum(e['affected_steps'][k] for e in group),
                                  episodes=sum(e['affected_steps'][k]>0 for e in group),
                                  episodes_with_event_in_first_50_steps=sum(e['first_fifty'][k]>0 for e in group),
                                  modes=dict(Counter(r['mode'] for e in group for r in e['native'] if r['event']==k))) for k in SIG.values()})
    with (out/'episodes.jsonl').open('x') as f:
        for e in rows:f.write(json.dumps(e)+'\n')
    (out/'summary.json').write_text(json.dumps(dict(all=reduce(rows),success=reduce([e for e in rows if e['success']]),
              failure=reduce([e for e in rows if not e['success']]),master_sha=sha(master),timeline_sha=sha(tl),source_logs=sources,
              code_sha=sha(Path(__file__)),scope='Only event families actually printed in deployed source; rejected candidate identities and route indices unavailable.'),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('research_root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();run(a.research_root,a.out)
