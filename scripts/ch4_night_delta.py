"""Idempotent incremental review of finished main results. No GPU or policy writes."""
from pathlib import Path
from collections import Counter
import fcntl, time, os, json,subprocess
from ch4_night_floor import MAIN,ROOT,read,logs,dump,measure,digest
from ch4_night_evidence import describe,simple
from ch4_night_terminal import terminal

SNAP=ROOT/'ch4_night_cohort_20270102a'
DELTA=ROOT/'ch4_night_delta_20270102a'

def cues(path):
    events=logs(path/'active/events.jsonl')
    def pick(tag):
        return [r for r in events if r['event']==tag]
    return dict(last_box=max((x['t']for x in pick('obs')if x['boxes']),default=None),
                last_cloud=max((x['t']for x in pick('obs') if x['native_cloud']),default=None),
                vote_yes=[x['t'] for x in pick('native_bound') if 'yes' in x['votes'].values()],
                bad_views=dict(Counter(str(x.get('reason','unknown'))for x in pick('station_failure'))),
                exits=[(x['t'],x.get('reason'))for x in pick('return_to_native')],
                triggers=[x['t']for x in pick('trigger')],
                overrides=len(pick('override')))

def hypotheses(b,x,terminal_info,notes):
    if b['success']:return ['preserve_positive_control']
    tags=[]
    if x['low_stop']:tags.append('floor_conflict_at_stop')
    elif x['old_below']:tags.append('floor_conflict_in_approach')
    elif x['kept']:tags.append('check_reobserved_instance')
    if terminal_info.get('local_stop'):
        tags.append('pointnav_stop_without_explicit_policy_stop')
    if b['steps']==500 and b['end']!=0:
        tags.append('budget_terminal')
        if notes['bad_views']:tags.append('inspect_failed_view_cost')
        if notes['vote_yes']:tags.append('inspect_approach_after_confirmation')
    if b['n_boxes']==0:
        tags.append('no_box_in_logged_observations')
    elif b['n_cloud']==0:
        tags.append('boxes_without_native_cloud')
    elif b['nav_stop']:
        tags.append('audit_terminal_identity_and_geometry')
    return tags or ['needs_trace_review']

def main():
    DELTA.mkdir(exist_ok=True)
    with (DELTA/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        meta=read(SNAP/'manifest.json')
        refs=read(MAIN/'comparison_reference.json')
        assert digest((MAIN/'comparison_reference.json').read_bytes())==meta['ref_sha']
        raw=(MAIN/'results.jsonl').read_bytes()
        seq=read(MAIN/'carryover.json')+[json.loads(x) for x in raw.splitlines() if x.endswith(b'}')]
        assert len(set(x['uid'] for x in seq))==len(seq)
        assert digest(dump([(x['uid'],x.get('action_sha256'),x['path']) for x in seq[:meta['end']]]).encode())==meta['uids_sha']
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        fresh=[]
        for order,x in enumerate(seq[meta['end']:],meta['end']+1):
            dest=DELTA/f"{order:04d}.json"
            if dest.exists():
                prev=read(dest)
                assert prev['uid']==x['uid'] and prev['fingerprint']==digest(dump(x).encode())
                continue
            b,tr=measure(x,refs,'main')
            m=describe(b,tr)
            flags=simple(m)
            p=Path(b['run'])
            extra=terminal(p,b['steps']) if b['nav_stop'] else {}
            notes=cues(p)
            check=hypotheses(b,flags,extra,notes)
            out=dict(order=order,commit=commit,uid=b['uid'],fingerprint=digest(dump(x).encode()),
                     outcome=b,screen=flags,events=m,terminal=extra,cues=notes,review_candidates=check)
            tmp=DELTA/(dest.name+'.tmp-'+str(os.getpid()))
            with tmp.open('x') as h:
                h.write(dump(out))
            tmp.replace(dest)
            fresh.append((order,b['uid'],b['original'],b['success'],check))
            time.sleep(.08)
        print('total',len(seq),'success',sum(int(x['success']) for x in seq),'new',fresh)

if __name__=='__main__':
    main()
