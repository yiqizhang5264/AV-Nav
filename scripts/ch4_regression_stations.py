"""Follow the evidence after a valid station projection with no target detection.

Reads ch4_regression_207.py output and original observation/event logs. Measures
occupancy of controller time, not the causal benefit from ending a visit.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys


def audit(record):
    w = record['record']
    path = Path(w['active_path'])/'active/events.jsonl'
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==record['events_file_sha256']
    events = [json.loads(z) for z in raw.splitlines()]
    obs = {e['t']:e for e in events if e['event']=='obs'}
    validity = [e for e in events if e['event']=='exposure' and e['check']['valid'] and e['projected']]
    no_box = [e for e in validity if not obs[e['t']]['boxes']]
    empty = {e['t'] for e in no_box}
    budget = [e['budget'] for e in events if e['event']=='round']
    assert all(k<=96 for k in budget)
    # Process the activation in log order. Do not carry flags across a
    # return, a floor archive or the next trigger. Read-only offline replay.
    active = None
    segments = []
    for e in events:
        key = e['event']
        if key=='trigger':
            active = dict(start=e['t'],track=e['track'], first=None, after=0, later_review=False, later_box=False)
            segments.append(active)
        if active is not None:
            if key=='exposure' and e['t'] in empty and active['first'] is None:
                active['first']=e['t']
            if active['first'] is not None and e['t']>active['first']:
                if key=='override':
                    active['after']+=1
                if key=='semantic_request':
                    active['later_review']=True
                if key=='obs' and e['boxes']:
                    active['later_box']=True
            if key in ('return_to_native','archive_budget'):
                active = None
    missing = [v for v in segments if v['first'] is not None]
    return dict(uid=w['uid'], category=w['category'], orig=w['orig'], success=w['success'],
                source=w['source'], count=w['count'], steps=w['new_n'], reviews=w['nreview'],
                n_exposure=w['exposure'], valid_projected=len(validity), zero_boxes=len(no_box),
                triggers=len(segments), activations_empty=len(missing),
                later_overrides=sum(v['after'] for v in missing),
                later_review=sum(v['later_review'] for v in missing),
                later_box=sum(v['later_box'] for v in missing),
                unbound_deferred=sum(e['event']=='early_deferred' and e['reason']=='unbound_surface' for e in events),
                unbound_end=sum(e['event']=='return_to_native' and e['reason']=='unbound_surface' for e in events),
                valid_t='|'.join(str(e['t']) for e in validity),
                zero_box_t='|'.join(str(e['t']) for e in no_box),
                zero_box_files='|'.join(e['name']+'.png' for e in no_box),
                segment_log=json.dumps(segments,separators=(',',':')))


def main(folder):
    records = [audit(json.loads(l)) for l in (folder/'evidence.jsonl').read_bytes().splitlines()]
    with (folder/'station207.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for name,group in [('regressed', [r for r in records if r['orig'] and not r['success']]),
                       ('retained', [r for r in records if r['orig'] and r['success']]),
                       ('all',records)]:
        keys='count triggers n_exposure valid_projected zero_boxes activations_empty later_overrides later_review later_box unbound_deferred unbound_end reviews'.split()
        def totals(lst):
            return {k:sum(r[k] for r in lst) for k in keys}
        print(name,len(group),totals(group))
        heavy=[r for r in group if r['count']>=100 and r['category']=='bed']
        print('bed >=100',len(heavy),totals(heavy))


if __name__=='__main__':
    main(Path(sys.argv[1]))
