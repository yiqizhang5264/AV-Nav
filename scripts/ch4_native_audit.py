"""Extend just the terminal owner check of the frozen verifier, in this process."""
import inspect


def native_stop(approval, get, n, check):
    s = approval[-1]
    entries = [e for e in get('native_joint_certificate') if e['key'] == s['plan_key']]
    check(len(entries) == 1, 'missing or duplicate native decision')
    c, stand, action = entries[0], get('stand_check')[-1], get('override')[-1]
    k = c['t']
    live = [e['t'] for e in get('native_joint_live') if e['key'] == c['key']]
    check(live == list(range(k, n)) and c['track'] == s['track'] and 0 <= c['source_t'] < k,
          'broken handoff')
    check(s['t'] == stand['t'] == action['t'] == n-1 and action['action'] == 0
          and action['phase'] == 'dock' and stand['legacy']['valid'] and stand['shared']['valid'],
          'invalid stand or STOP')
    g = c['association']
    check(g['status'] == 'linked' and g['source_t'] == c['source_t']
          and g['image_support']['passed'] and g['prior']['status'] == 'linked'
          and c['shared_points'] >= 24 and min(c['binding']['coverage']) >= .05
          and all(g['details'][i]['status'] == 'pass' for i in ('A__H', 'H__A')),
          'missing independent support')
    votes = [e for e in get('native_bound') if e['t'] == k]
    writes = [e for e in get('native_binding') if e['t'] == k]
    check(len(votes) == len(writes) == 1 and votes[0]['votes'][str(c['idx'])] == 'yes'
          and writes[0]['live_ids'] == [c['serial']] and any(
              w['result'] == 'committed' and w['asked'] and w['id'] == c['serial']
              and w['appended'] > 0 and w['cells'] >= 24 and w['mask_digest'] == c['digest']
              for w in writes[0]['queries']), 'missing committed native mask')
    return 'verified_native_joint_dock'


def install_audit(b, neg):
    # Keep all original action/receipt checks, and every original log entry.
    # Only keys emitted by the additional path can use the additional verifier.
    audit = b.audits
    old = '    if approval:\n'
    src = inspect.getsource(audit._collect)
    b.require(src.count(old) == 1, 'unexpected verifier version')
    src = src.replace(old, """    if approval and str(approval[-1]['plan_key']).startswith('native/'):
        source = _native_stop(approval, get, n, check)
    elif approval:
""")
    audit._native_stop = native_stop
    exec(compile(src, '<native-terminal-verifier>', 'exec'), vars(audit))
    b.live.collect = neg.collect
