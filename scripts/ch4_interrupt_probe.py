"""Isolated natural reset against the archived naming arm. No queue writes."""
import hashlib
import os
import time

import ch4_revoke_probe as probe

batch = probe.batch
HOOK = 'ch4_interrupt_live:install'
original_census = batch.census
audit = batch.collect


def prepare(commit, uid):
    row = batch.read(batch.MAIN/'comparison_reference.json')[uid]
    matches = [r for r in batch.lines(batch.MAIN/'results.jsonl') if r['uid']==uid]
    batch.require(len(matches)==1, 'need one matching historical episode')
    old = matches[0]
    run = batch.Path(old['path'])
    batch.require(old['policy_commit']==batch.BASE and old['hook']==batch.HOOKS['A']
                  and batch.read(batch.live.check_spec(row))['initial_fork'] is None
                  and batch.read(run/'identity.json')['episode_sha256']==row['canonical_sha256']
                  and batch.read(run/'executed.json')['executed_sha256']==old['action_sha256'],
                  'wrong history')
    spec = dict(row, history=str(int(row['baseline_success']))+str(int(old['success'])),
                old_run=str(run), old_actions=old['action_sha256'], old_steps=old['steps'],
                multi=False, old_misses=[], order='B')
    batch.roster = lambda: [spec]
    batch.BATCH = hashlib.sha256(uid.encode()).hexdigest()
    batch.DIGEST = old['action_sha256']
    batch.PORTS = range(35100, 35997, 3)
    batch.HOOKS['B'] = HOOK
    batch.LIMITS.update(gpu_order=[0], main_lanes=1, main_age=150, load=75,
                        cold=17408, warm=11776, mean_util=60, window=9)
    cfg = batch.setup(commit)
    cfg.update(hooks={'B':HOOK}, ordering='single unforced reset; historical A, live B',
               devices=dict(policy=0, vision=0, orientation=0, qwen='cpu'))
    for name in ('ch4_interrupt_live.py','ch4_interrupt_probe.py','ch4_assoc20.py',
                 'ch4_revoke_probe.py','ch4_name_live.py'):
        cfg['sources'][name] = batch.sha(batch.HERE/'scripts'/name)
    batch.live.collect = collect
    return cfg


def collect(run, row, commit, chat, first, *, expected_hook):
    out = audit(run, row, commit, chat, first, expected_hook=expected_hook)
    old = batch.lines(batch.Path(row['old_run'])/'prefix.jsonl')
    new = batch.lines(run/'prefix.jsonl')
    events = batch.lines(run/'active/events.jsonl')
    def steps(key):
        return [e['t'] for e in events if e['event']==key]
    changes = steps('observation_interrupt')
    for t in changes:
        batch.require(t not in steps('override') and t in steps('native_guard')
                      and any(e['event']=='interrupt_check' and e['t']==t and e['allow']
                              for e in events), 'unverified transfer')
    def first_diff(key):
        return next((i for i,(x,y) in enumerate(zip(old,new)) if x[key]!=y[key]),None)
    return dict(out, interruptions=changes, first_different_action=first_diff('action'),
                first_different_sensor=first_diff('pre'), common_steps=min(len(old),len(new)))


def census(warm):
    allow = original_census(warm)
    if not allow:
        return {}
    # Do not take the start window of an earlier queue. In particular both
    # main and association workers must have finished loading before admission.
    for name in ('ch4_assoc20_20261229a','ch4_negpairs_20261231a','ch4_p1pairs_20261231a',
                 'ch4_joint28_20261231a','ch4_p0_idle2_20270101a'):
        state = batch.read(batch.R/name/'progress.json')
        if state['stage'] in ('complete','needs_audit','interrupted'):
            continue
        if state.get('gpu') == 0:
            if state['stage'] != 'running' or not state['current'].get('run'):
                return {}
            prefix = batch.Path(state['current']['run'])/'prefix.jsonl'
            if not prefix.is_file() or time.time()-prefix.stat().st_mtime > 300:
                return {}
            if prefix.stat().st_size < 5000:
                return {}
        elif name.startswith('ch4_assoc') and state['stage'] != 'running':
            return {}
    return allow


if __name__ == '__main__':
    os.nice(max(0, 18-os.nice(0)))
    probe.prepare = prepare
    # The generic probe uses 1 as a preferred lane. Restrict it to this arm.
    class Lane(probe.Probe):
        def admit(self, preferred):
            return super().admit(0)
    probe.Probe = Lane
    batch.census = census
    probe.main()
