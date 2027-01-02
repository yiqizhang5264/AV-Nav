"""Read-only comparison of four live resets. All t refer to pre-action observations."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


UID = '4ok3usBNeis:61'
REFERENCE = 'ch4_opportunity34_20270102d'
# Offline annotation from docs/ch4_region_20270102/report.md, never a policy input.
E_XY, HEIGHT, RADIUS, HEIGHT_TOL = (1.15, -1.60), 2.60, .50, .20


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def rows(path, digest):
    raw = path.read_bytes() if path.is_file() else b''
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('receipt hash mismatch for ' + path.name)
    for line in raw.splitlines(keepends=True):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            if digest or line.endswith(b'\n'):
                raise
            # A writer may still be appending the final record.


def near(point):
    return bool(point) and math.dist(point, E_XY) <= RADIUS


def spans(times):
    """Inclusive, contiguous action ranges."""
    out = []
    for t in times:
        if not out or out[-1][1] + 1 != t:
            out.append([t, t])
        else:
            out[-1][1] = t
    return out


def frontier(room, dist, trace, overrides):
    first = None
    selected, free, held = [], [], []
    for r in room:
        if r['event'] != 'frontier' or r['t'] not in dist:
            continue
        t = r['t']
        matches = [c for c in r['candidates'] if near(c['xy'])]
        if first is None and matches:
            c = min(matches, key=lambda p: math.dist(p['xy'], E_XY))
            rank = next((i for i, xy in enumerate(r['sa'], 1)
                         if math.dist(xy, c['xy']) < 1e-4), None)
            first = dict(t=t, n=len(r['candidates']), matches=len(matches),
                         candidate={k: c[k] for k in ('xy', 'raw', 'adjusted', 'relevance')},
                         sa_rank=rank, native=r['native'], selected=r['selected'], reason=r['reason'])
        if near(r['selected']):
            selected.append(t)
            (held if r['held'] else free).append(t)
    # A turn or a blocked forward can consume a decision without reducing range.
    # A terminal action with no next pose cannot establish motion or arrival.
    forwards = [t for t in selected if t not in overrides and trace[t]['action'] == 1]
    progress = [t for t in forwards if t+1 in dist and dist[t+1] < dist[t] - 1e-4]
    return dict(first_candidate=first, first_free_selection_t=next(iter(free), None),
                selected_spans=spans(selected), selected_steps=len(selected), held_steps=len(held),
                forward_steps=len(forwards), closing_forward_spans=spans(progress))


def evidence(trace, events, room):
    # Habitat GPS logs [right, height, backward]. Policy XY is [forward, left].
    dist = {p['t']: math.dist((-p['gps'][2], -p['gps'][0]), E_XY)
            for p in trace if abs(p['gps'][1] - HEIGHT) <= HEIGHT_TOL}
    obs = [e for e in events if e['event'] == 'obs']
    overrides = {e['t'] for e in events if e['event'] == 'override'}
    scores = {o['t']: max(b[1] for b in o['boxes']) for o in obs if o['t'] in dist and o['boxes']}
    best = min(dist, key=dist.get, default=None)
    return dict(first_floor_t=next(iter(dist), None),
                E_frontier=frontier(room, dist, trace, overrides) if room else None,
                first_reached_E_t=next((t for t, d in dist.items() if d <= RADIUS), None),
                nearest_E=dict(t=best, m=round(dist[best], 4)) if best is not None else None,
                floor_first_box_t=next(iter(scores), None),
                floor_first_box_ge_080_t=next((t for t, s in scores.items() if s >= .8), None),
                floor_peak_score=max(scores.values(), default=None),
                floor_first_cloud_t=next((o['t'] for o in obs if o['t'] in dist and o['native_cloud']), None),
                native_yes_ts=[e['t'] for e in events if e['event'] == 'native_bound'
                               and 'yes' in e['votes'].values()],
                trigger_ts=[e['t'] for e in events if e['event'] == 'trigger'],
                last_obs={k: obs[-1][k] for k in ('t', 'phase', 'native_cloud')} if obs else None)


def terminal(rec, arm, trace, code):
    acts = [p['action'] for p in trace]
    if not (code == 0 and rec['uid'] == UID and rec['arm'] == arm
            and rec['steps'] == len(acts) and 0 < len(acts) <= 500
            and 0 not in acts[:-1] and (len(acts) == 500 or acts[-1] == 0)
            and rec['action_sha256'] == hashlib.sha256(bytes(acts)).hexdigest()
            and rec['success'] in (0, 1) and 0 <= rec['spl'] <= 1):
        raise ValueError('inconsistent terminal receipt')
    keys = ('success', 'spl', 'steps', 'stop_source', 'reason', 'distance_to_goal',
            'triggers', 'reviews', 'positives', 'qwen_calls', 'active_steps')
    return {k: rec[k] for k in keys}


def inspect_arm(root, arm, historical=False):
    path = root/'episodes'/'0378'/arm/'attempt_01'
    if not path.is_dir():
        return dict(status='not_started'), []
    run = path/'run'
    rec = read(path/'verified.json')
    code = read(path/'exit.json').get('code')
    trace = list(rows(run/'prefix.jsonl', rec.get('prefix_sha')))
    if any(p['t'] != i for i, p in enumerate(trace)):
        raise ValueError('missing or repeated prefix step')
    n = len(trace)
    events = [e for e in rows(run/'active/events.jsonl', rec.get('event_sha')) if e['t'] < n]
    room = [] if historical else list(rows(path/'room.jsonl', rec.get('room_sha256')))
    if any(r['arm'] != arm for r in room):
        raise ValueError('mixed arms')
    decisions = [r for r in room if r['event'] == 'frontier' and r['t'] < n]
    times = [r['t'] for r in decisions]
    if times != sorted(set(times)):
        raise ValueError('duplicate or out-of-order frontier decisions')
    result = dict(status='partial', actions_logged=n, terminal=None)
    if rec:
        result.update(status='verified', terminal=terminal(rec, arm, trace, code))
    elif code:
        result.update(status='failed', exit_code=code)
    elif code == 0 or (run/'outcome.json').exists():
        result.update(status='unverified_exit')
    if trace:
        result.update(last_action=trace[-1]['action'], **evidence(trace, events, room))
        if room:
            result.update(frontier_steps=len(decisions), hold_overrides=sum(r['held'] for r in decisions))
    return result, trace


def compare(a, b):
    # Unequal lengths alone are not a fork in the overlapping observations.
    def first(key):
        return next((p['t'] for p, q in zip(a, b) if p[key] != q[key]), None)
    pre, act = first('pre'), first('action')
    return dict(overlap=min(len(a), len(b)), first_pre_t=pre, first_action_t=act,
                actions=[a[act]['action'], b[act]['action']] if act is not None else None)


def summary(root, reference):
    progress = read(root/'progress.json')
    report = dict(uid=UID, stage=progress.get('stage'), commit=progress.get('commit'),
                  E=dict(xy=E_XY, radius_m=RADIUS, gps_height=HEIGHT, height_tolerance_m=HEIGHT_TOL),
                  arms={}, comparisons={})
    traces = {}
    for name in ('A', 'B', 'C', 'D', 'old_B'):
        old = name == 'old_B'
        try:
            result, traces[name] = inspect_arm(reference if old else root, name[-1], old)
        except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
            result = dict(status='invalid', error=str(exc))
        if old:
            report['old_B'] = result
        else:
            report['arms'][name] = result
    for a, b in [*itertools.combinations('ABCD', 2), ('A', 'old_B')]:
        if traces.get(a) and traces.get(b):
            report['comparisons'][a + '_vs_' + b] = compare(traces[a], traces[b])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument('root', type=Path, nargs='?')
    arg.add_argument('--root', dest='run_root', type=Path)
    parser.add_argument('--reference', type=Path, help='Historical opportunity34 root')
    args = parser.parse_args()
    root = (args.root or args.run_root).resolve()
    print(json.dumps(summary(root, args.reference or root.parent/REFERENCE), allow_nan=False))
