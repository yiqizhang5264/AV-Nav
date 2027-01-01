"""One unforced live reset on surplus capacity. The preceding D run is read-only."""
from collections import deque
import fcntl
import os
from pathlib import Path
import subprocess as sp
import sys
import time
import traceback

import ch4_native14 as native
from ch4_native_audit import native_stop

b, p, metric = native.b, native.probe, native.metric
read, check = b.read, b.require
UID = 'XB4GS9ShBRE:14'
HOOK = 'ch4_relink:install'
REFERENCE = b.R / 'ch4_native14_20270101a'
REFERENCE_PLAN = 'e013a07be1faecf72248b34c5effb0738446853af56fa2f26aa6701a016b2132'
BASE = 'dbc965beb5b18403180a5dec22157a99f9361a59'


def verify_link(c, get, check):
    """A delayed link needs its own fresh observation and the original receipt."""
    t, v, key = c['t'], c['vote_t'], c['serial']
    check(0 <= v == c['source_t'] < t <= v+96 and c['live_ids'] == [key],
          'stale or ambiguous relink receipt')
    at = lambda event, step: [e for e in get(event) if e['t'] == step]
    votes, writes = at('native_bound', v), at('native_binding', v)
    check(len(votes) == len(writes) == 1 and votes[0]['votes'][str(c['idx'])] == 'yes'
          and writes[0]['live_ids'] == [key] and any(
              q['result'] == 'committed' and q['asked'] and q['id'] == key
              and q['index'] == c['idx'] and q['appended'] > 0 and q['cells'] >= 24
              and q['mask_digest'] == c['digest'] for q in writes[0]['queries']),
          'unbound original semantic confirmation')
    past, current = at('obs', v), at('obs', t)
    check(len(past) == len(current) == 1 and past[0]['floor'] == current[0]['floor']
          and 0 <= c['current_idx'] < len(current[0]['boxes']) and at('relink_attempt', t),
          'missing same-floor independent observation')
    g = c['association']
    check(g['status'] == 'linked' and g['source_t'] == v and g['image_support']['passed']
          and g['prior']['status'] == 'linked' and c['shared_points'] >= 24
          and min(c['binding']['coverage']) >= .05
          and all(g['details'][i]['status'] == 'pass' for i in ('A__H', 'H__A')),
          'missing independent geometric evidence')


def stop_owner(approval, get, n, check):
    stop = approval[-1]
    certs = [c for c in get('native_joint_certificate') if c['key'] == stop['plan_key']]
    check(len(certs) == 1, 'missing or duplicate certificate')
    c = certs[0]
    if not c.get('delayed'):
        return native_stop(approval, get, n, check)
    verify_link(c, get, check)
    live = [e['t'] for e in get('native_joint_live') if e['key'] == c['key']]
    stand, action = get('stand_check')[-1], get('override')[-1]
    check(live == list(range(c['t'], n)) and c['track'] == stop['track']
          and stop['t'] == stand['t'] == action['t'] == n-1 and action['action'] == 0
          and action['phase'] == 'dock' and stand['legacy']['valid'] and stand['shared']['valid'],
          'broken handoff or missing dual-cloud stand checks')
    return 'verified_native_joint_dock'


def setup(commit):
    check(b.sha(REFERENCE/'plan.json') == REFERENCE_PLAN, 'changed D plan')
    frozen = read(REFERENCE/'plan.json')
    check(frozen['commit'] == BASE, 'unexpected D commit')
    cfg = p.prepare(commit, UID)
    row, = cfg['rows']
    for k in ('env', 'python', 'supervisor', 'dataset', 'model', 'voxel', 'budget',
              'seed', 'side_unknown_fraction'):
        check(cfg[k] == frozen[k], 'runtime drift: ' + k)
    for name, digest in frozen['sources'].items():
        check(b.sha(b.HERE/'scripts'/name) == digest, 'frozen dependency changed: ' + name)
        cfg['sources'][name] = digest
    for rel in sp.check_output(['git', 'diff', '--name-only', BASE, commit, '--', 'scripts'],
                               cwd=b.HERE, text=True).splitlines():
        cfg['sources'][rel.removeprefix('scripts/')] = b.sha(b.HERE/rel)
    for name in ('ch4_relink.py', 'ch4_relink_stand.py', 'ch4_relink_single.py'):
        check(cfg['sources'].get(name) == b.sha(b.HERE/'scripts'/name), 'missing source ' + name)
    ref_path = read(REFERENCE/'unified.json')[UID]['path']
    ref = metric.outcome(row, ref_path, 'D', p.HOOK, BASE)
    check(ref['uid'] == UID, 'wrong D episode')
    b.PORTS = range(37002, 37899, 3)
    b.HOOKS = {'E': HOOK}
    row['order'] = 'E'
    native.d.neg.H['B'] = HOOK
    b.audits._native_stop = stop_owner
    collect = b.live.collect

    def collect_e(*args, **kwargs):
        rec = collect(*args, **kwargs)
        rec['arm'] = 'E'
        return rec

    b.live.collect = collect_e
    cfg.update(hooks=b.HOOKS, port_range=[b.PORTS.start, b.PORTS.stop],
               batch='delayed native handoff and local docking, single reset, 500 actions including STOP',
               source=str(REFERENCE/'plan.json'), source_sha256=REFERENCE_PLAN,
               reference_commit=BASE, reference_arm='D', reference=ref)
    return cfg


def available(slot, windows):
    # The D runner already reserves resources for main, P0, P1, joint28 and dock14.
    # Give D first refusal on its preferred eligible device, not the whole host.
    other = read(REFERENCE/'progress.json')
    idle = other['stage'] in p.DONE or other['stage'] in (
        'missing_reference', 'waiting_for_existing_C_only')
    snapshot = p.census(slot, windows)
    if idle:
        return snapshot
    if other.get('gpu') is not None:
        snapshot.pop(other['gpu'], None)
    elif slot:
        # The warm census contains only our device. Yield it if D needs a new
        # slot during this transition. Never interrupt a launched episode.
        return {}
    else:
        reserved = next((g for g in b.LIMITS['gpu_order'] if g in snapshot), None)
        snapshot.pop(reserved, None)
    return snapshot


class Lane(p.probe.Probe):
    def admit(self, preferred):
        windows = {g: deque(maxlen=b.LIMITS['window']) for g in b.LIMITS['gpu_order']}
        b.census = lambda warm: available(self.slot, windows)
        # Keep both full nine-sample gates, before services and before the policy.
        # No transient low-memory exception on this additional worker.
        return super().admit(None)


def compare(cfg, result):
    row, = cfg['rows']
    new = metric.outcome(row, result['path'], 'E', HOOK, cfg['commit'])
    events = b.lines(Path(new['path'])/'active/events.jsonl')
    get = lambda tag: [e for e in events if e['event'] == tag]
    delayed = [c for c in get('native_joint_certificate') if c.get('delayed')]
    for c in delayed:
        verify_link(c, get, check)
    stops = [s for s in get('stop_approved') if str(s['plan_key']).startswith('native/')]
    check(bool(stops) == new['native_dock_stop'], 'stop owner mismatch')
    if stops:
        check(stop_owner(stops, get, new['steps'], check) == new['source'], 'unverified native stop')
    return dict(metric.paired(cfg['reference'], new, 'D'),
                delayed_entries=[c['t'] for c in delayed],
                relink_attempts=[e['t'] for e in get('relink_attempt')],
                qwen_calls=new['qwen_calls'], reason=result['reason'],
                distance_to_goal=result['distance_to_goal'])


def main():
    os.nice(max(0, 18-os.nice(0)))
    commit, dest = sys.argv[1:]
    cfg = setup(commit)
    if dest == '--check':
        windows = {g: deque(maxlen=b.LIMITS['window']) for g in b.LIMITS['gpu_order']}
        print('preflight', UID, commit, cfg['hooks'], cfg['reference']['steps'], available(None, windows))
        return
    root = Path(dest).resolve()
    check(root.parent == b.R and root.name.startswith('ch4_relink_'), 'unsafe run path')
    if root.exists():
        check((root/'plan.json').is_file() and read(root/'plan.json') == cfg,
              'refusing to enter unrelated run')
    else:
        root.mkdir()
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root/'plan.json').exists():
            b.write(root/'plan.json', cfg)
        check(read(root/'plan.json') == cfg, 'resume config changed')
        if (root/'result.json').exists():
            print('already verified', read(root/'result.json'))
            return
        hardware = sp.check_output(['nvidia-smi', '--query-gpu=index,name,uuid,driver_version',
                                    '--format=csv'], text=True)
        b.write(root/('start_%d.json' % time.time_ns()), dict(
            time=time.time(), argv=sys.argv, cwd=os.getcwd(), pid=os.getpid(), hardware=hardware))
        runner = Lane(root, cfg)
        try:
            try:
                result = runner.submit(cfg['rows'][0], 'E', None)
                check(result['uid'] == UID and result['arm'] == 'E' and result['hook'] == HOOK,
                      'unexpected terminal')
            finally:
                runner.release()
            pair = compare(cfg, result)
            b.save(root/'comparison.json', pair)
            b.write(root/'result.json', result)
            runner.status('complete', result=result, comparison=pair)
        except BaseException:
            runner.status('check_required', error=traceback.format_exc()[-1200:])
            raise


if __name__ == '__main__':
    main()
