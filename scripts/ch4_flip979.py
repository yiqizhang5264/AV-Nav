"""Audit a fixed main ledger, original HM3Dv1 action logs and two independent controls.

Run with VLFM Python, argument = new output directory. No policy imports or GPU.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import re
import sys

ROOT = Path('/home/zyq/AV-Nav/runs')
MAIN = ROOT / 'ch4_hm3dv1_name_20261228a'
NATIVE = ROOT / 'ch4_native_2000_20261212_a'
NAME = ROOT / 'ch4_name39_20261227a'
MASTER = Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/data/episode_master_index.csv')
IDS = '41323d22357d9db007a2e237191df3cfb18e1cf4706d924e3e943f0135df3723'
STEP = re.compile(r'Step:\s*(\d+)\s*\|\s*Mode:\s*(.*?)\s*\|\s*Action:\s*(\d+)')
VOX = re.compile(r'self.voxel_size:\s*([\d.]+)')


def read(p):
    return json.loads(p.read_bytes())


def lines(p, limit=None):
    data = []
    with p.open('rb') as f:
        for s in f:
            if s.strip():
                data.append(json.loads(s))
            if limit and len(data) == limit:
                break
    return data


def table(p, data):
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def history(items, master):
    intervals = defaultdict(list)
    for x in items:
        r = master[x['uid']]
        intervals[r['stdout_path']].append((int(r['stdout_first_step_line']),
                                            int(r['stdout_stats_line']), x['uid']))
    hist = defaultdict(list)
    for path, spans in intervals.items():
        k = 0
        spans.sort()
        vox = set()
        with open(path, errors='replace') as f:
            for i, s in enumerate(f, 1):
                if 'self.voxel_size:' in s:
                    vox.update(map(float, VOX.findall(s)))
                while k < len(spans) and i >= spans[k][1]:
                    k += 1
                if k == len(spans):
                    break
                if i >= spans[k][0] and 'Step:' in s:
                    a = STEP.search(s)
                    if a:
                        hist[spans[k][2]].append((int(a[1]), int(a[3]), a[2], i))
        assert vox == {.25}, (path, vox)
    return hist


def diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def through(a, b, t):
    return (t is not None and min(len(a), len(b)) > t and
            all(x['pre'] == y['pre'] for x, y in zip(a[:t+1], b[:t+1])) and
            [x['action'] for x in a[:t]] == [y['action'] for y in b[:t]])


def controls(x, prefix, ov, native_ids, other, offline):
    uid, i = x['uid'], x['global_index']
    ctrl = dict(native_repeat=None, native_diff=None, native_pre_equal=None,
                native_fork_override=None, native_voxel=None, native_run=None,
                name_t=None, name_match=None, name_class=None, name_verdict=None,
                name_success=None, name_steps=None, name_actions_equal=None, name_run=None)
    if i in native_ids:
        p = Path(read(NATIVE/'slots'/('%04d' % i)/'native_origin.json')['folder'])
        a = read(p/'outcome.json')
        assert a['identity'] == uid and not a['truncated_protocol']
        assert read(p/'identity.json')['episode_sha256'] == read(Path(x['path'])/'identity.json')['episode_sha256']
        trace = lines(p/'prefix.jsonl')
        t = diff([e['action'] for e in trace], [e['action'] for e in prefix])
        vs = VOX.findall((p/'worker.log').read_text(errors='replace'))
        ctrl.update(native_repeat=int(a['metrics']['success']), native_diff=t,
                    native_pre_equal=through(trace, prefix, t), native_fork_override=t in ov,
                    native_voxel=vs[0] if vs else None, native_run=str(p))
    if uid in other:
        y, key = other[uid], offline[uid]
        t = key['t']
        p = Path(y['path'])
        trace = lines(p/'prefix.jsonl')
        ev = lines(p/'active/events.jsonl')
        same = through(prefix, trace, t) and any(
            e['event'] == 'semantic_request' and e['t'] == t and e['request_sha'] == key['request']
            for e in ev)
        a = next((e for e in ev if e['event'] == 'review' and e['t'] == t and same), {})
        ctrl.update(name_t=t, name_match=same, name_class=a.get('result', {}).get('category'),
                    name_verdict=a.get('verdict'), name_success=y['success'], name_steps=y['steps'],
                    name_actions_equal=x['action_sha256'] == y['action_sha256'], name_run=str(p))
    return ctrl


def examine(x, m, hist, ref, idx, native_ids, other, offline):
    uid = x['uid']
    d = Path(x['path'])
    assert m['dataset_row_sha256'] == ref['dataset_row_sha256']
    assert int(m['global_index']) == int(ref['global_index']) == x['global_index']
    assert m['failure_reason'] == x['source_tag'] == ref['failure_reason']
    assert m['target_category'] == x['category']
    bm = json.loads(m['metrics_json'])
    assert int(bm['success']) == ref['baseline_success'] and abs(bm['spl'] - ref['baseline_spl']) < 1e-8
    assert [v[0] for v in hist] == list(range(int(m['action_print_count'])))
    ex = read(d/'executed.json')
    a = ex['actions']
    assert ex['uid'] == uid and len(a) == x['steps'] and ex['metrics']['success'] == x['success']
    assert hashlib.sha256(bytes(a)).hexdigest() == x['action_sha256']
    log = (d/'worker.log').read_text(errors='replace')
    vox = set(map(float, VOX.findall(log)))
    modes = {int(k): mode for k, mode, _ in STEP.findall(log)}
    end = modes.get(len(a)-1)
    ev = lines(d/'active/events.jsonl')
    events = defaultdict(list)
    for e in ev:
        events[e['event']].append(e)
    assert [e['t'] for e in events['obs']] == list(range(len(a)))
    ov = {e['t']: e for e in events['override']}
    assert all(a[t] == e['action'] for t, e in ov.items())
    first = min(ov, default=None)
    fork = diff([v[1] for v in hist], a)
    v = hist[fork] if fork is not None and fork < len(hist) else None
    if fork is None:
        when = 'same'
    elif first is None:
        when = 'no_override'
    else:
        when = 'before' if fork < first else 'at' if fork == first else 'after'
    stop = x['stop_source']
    kind = 'active' if stop.endswith('dock') else stop
    if stop == 'native':
        kind = 'no_frontier' if 'No frontiers found during exploration, stopping.' in log else 'native_' + str(end)
    assert (kind == 'active') == bool(events['stop_approved'])
    assert (a[-1] != 0) == (kind == 'budget')
    changed = int(bm['success']) != x['success']
    prefix = lines(d/'prefix.jsonl') if changed or uid in other or x['global_index'] in native_ids else []
    if prefix:
        assert [e['action'] for e in prefix] == a and [e['t'] for e in prefix] == list(range(len(a)))
    step_list = lambda k: ','.join(str(e['t']) for e in events[k])
    def briefs(k, field):
        return ','.join(str(e['t']) + ':' + str(e.get(field, '?')) for e in events[k])
    pair = str(int(bm['success'])) + str(x['success'])
    return dict(uid=uid, group='selected92' if idx < 92 else 'remaining', idx=x['global_index'],
                category=x['category'], pair=pair, baseline=int(bm['success']), current=x['success'],
                baseline_spl=bm['spl'], current_spl=x['spl'], baseline_reason=m['failure_reason'],
                reason=x['reason'], terminal=kind, stop_source=stop, distance_m=x['distance_to_goal'],
                baseline_steps=len(hist), steps=len(a), first_diff=fork, original_mode=v[2] if v else None,
                original_action=v[1] if v else None, original_line=v[3] if v else None,
                current_mode=modes.get(fork), current_action=a[fork] if fork is not None and fork < len(a) else None,
                fork_order=when, override_at_fork=fork in ov, override_phase=ov.get(fork, {}).get('phase'),
                first_override=first, n_override=len(ov), n_trip=sum(e['phase']!='native' for e in ov.values()),
                n_trigger=len(events['trigger']), triggers=step_list('trigger'),
                n_semantic=len(events['semantic_request']), semantic=step_list('semantic_request'),
                reviews=briefs('review','verdict'), returns=briefs('return_to_native','reason'),
                switches=step_list('switched'), current_voxel=','.join(map(str,sorted(vox))),
                policy_diff=x['baseline_policy_diff'], version=x.get('policy_commit','79ac5dc')[:7],
                **controls(x, prefix, ov, native_ids, other, offline),
                stdout=m['stdout_path'], stdout_first=m['stdout_first_step_line'],
                stdout_stats=m['stdout_stats_line'], run=x['path'], row_sha256=m['dataset_row_sha256'],
                action_sha256=x['action_sha256'])


def main(dst):
    assert not dst.exists()
    base = read(MAIN/'boundary_prior.json')
    active = base + [read(MAIN/('retained_verified_'+k+'.json')) for k in ['0','1','1b','3']]
    active += lines(MAIN/'results.jsonl', 5)
    keys = [x['uid'] for x in active]
    assert len(keys) == len(set(keys)) == 979 and hashlib.sha256('\n'.join(keys).encode()).hexdigest() == IDS
    ref = read(MAIN/'comparison_reference.json')
    with MASTER.open(encoding='utf-8-sig') as f:
        master = {x['episode_uid']: x for x in csv.DictReader(f)}
    assert len(master) == 2000 and not any(ref[u]['baseline_success'] for u in keys[:92])
    other = {x['uid']: x for x in lines(NAME/'results.jsonl')}
    offline = read(NAME/'queue.json')['offline']
    native_ids = set(read(NATIVE/'progress.json')['indices'])
    hist = history(active, master)
    data = []
    for idx, x in enumerate(active):
        data.append(examine(x, master[x['uid']], hist[x['uid']], ref[x['uid']], idx,
                            native_ids, other, offline))
    dst.mkdir()
    table(dst/'audit.csv', data)
    for key in ('10', '01'):
        subset = [x for x in data if x['pair']==key]
        table(dst/('lost.csv' if key=='10' else 'recovered.csv'), subset)
        for field in ['terminal', 'fork_order', 'native_repeat', 'name_match', 'current_voxel']:
            print(key, field, Counter(x[field] for x in subset))
    print(Counter(x['pair'] for x in data))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
