"""Replay handback checks on verified pre-action observations without using simulator labels."""
from pathlib import Path
import argparse
import json
import numpy as np
from ch4_assoc_env import check,digest,load,save
from ch4_reconcile import reconcile,restrict

def audit(a):
    records=load(a.branch/'receipts.json')
    inputs=load(a.frames/'rebuild.json')
    events=list(map(json.loads,(a.online/'active/events.jsonl').read_bytes().splitlines()))
    sw,=[x for x in events if x['event']=='switched']
    event,=[x for x in events if x['event']=='contradiction' and x['t']==sw['t_evidence']]
    votes={x['t']:x['votes'] for x in events if x['event']=='native_bound'}
    t=sw['t_evidence']
    goal=np.asarray(event['goal'])
    snap=a.online/'active'/f"switch_{sw['t']}.npz"
    old=np.load(snap)
    check(np.allclose(old['old_goal'],goal),'pre-handoff movement')
    hist,cur=[],[]
    for rec in records:
        s=rec['t']
        if not rec['usable'] or s>t:
            continue
        i=rec['index']
        check(votes[s].get(str(i))==rec['vote'],'vote disagreement')
        path=a.frames/f't{s}.npz'
        check(digest(path)==inputs['frames'][s]['sha256'],'archive')
        with np.load(path) as f:
            v=dict({k:f[k] for k in ('pose','axes','depth','f')},mask=f['masks'][i])
        (cur if s==t else hist).append(dict(view=v,t=s,idx=i,vote=rec['vote']))
    cert=reconcile(hist,cur,goal)
    check(cert and all(np.array_equal(old[k],cert[k]) for k in ('preferred','opposed')),'pair mismatch')
    check(np.array_equal(restrict(old['cloud'],cert,goal),old['keep']),'requires native subset')
    def test(h,c,g=goal):
        z=reconcile(h,c,g)
        return None if z is None else [z['trace'][k] for k in ('neg_t','pos_t','t')]
    neg,pos=sorted(cur,key=lambda r:r['vote'])
    fixed=[r for r in hist if r['t'] in [cert['trace']['neg_t'],cert['trace']['pos_t']]]
    scenarios=dict(observed=test(hist,cur),no_only=test(hist,[neg]),yes_only=test(hist,[pos]),
        swapped=test(hist,[dict(neg,vote='yes'),dict(pos,vote='no')]),
        both_yes=test(hist,[dict(neg,vote='yes'),pos]),both_no=test(hist,[neg,dict(pos,vote='no')]),
        already_switched=test(hist,cur,np.asarray(sw['new'])),no_history=test([],cur),
        repeated_station=test([dict(x,vote='yes') for x in cur],cur),
        fixed_pair=test(fixed,cur))
    leave_one_out={f"{r['t']}_{r['idx']}":test([x for x in hist if x is not r],cur) for r in hist if r['vote']=='yes'}
    for row in fixed:
        scenarios[f"only_prior_{row['t']}"]=test([row],cur)
    audit=dict(online=str(a.online),source_hash=digest(__file__),snapshot_hash=digest(snap),
        receipts_hash=digest(a.branch/'receipts.json'),history_length=len(hist),
        scenarios=scenarios,leave_one_out=leave_one_out)
    save(a.out,audit)
    print(scenarios,leave_one_out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('branch','frames','online','out'):
        p.add_argument(key,type=Path)
    audit(p.parse_args())
