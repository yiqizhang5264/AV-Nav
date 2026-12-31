"""Freeze and validate the two historical strata for the P1 reset pairs.

Rebuild locally with python scripts/ch4_p1_cohort.py <local runs directory>.
The experiment consumes only the checked-in metadata and read-only receipts.
"""
from collections import Counter
import csv
import hashlib
import io
from itertools import islice, zip_longest
import json
from pathlib import Path

CUT = 1798683550
SEED = 100
MANIFEST = Path(__file__).resolve().parents[1] / 'configs' / 'ch4_p1_63.json'
DIGEST = '81b2492b4b579e557a59578fd4dcb7a135a30b6505016382b1b750049d009da9'
SOURCES = {
    'audit': 'fcee4a90e65aeb4fb551eca94ba8ad1a05eca500acf014c382082cf887e36941',
    'retry_table': '60246313666adef1a1d47672f706669777148c28af2d64e4a585071c1644d354',
    'baseline': '960d788abd89c21da783294bcaa84de639c5b91f87fec021de671dd9928c371c',
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def interleave(records):
    """Fixed seed, balanced arm order per stratum, independent of trial length."""
    require(Counter(r['history'] for r in records) == {'10': 31, '01': 32}, 'stratum sizes')
    for key in ('uid', 'global_index'):
        require(len({r[key] for r in records}) == 63, 'cohort overlap: ' + key)
    strata = []
    for j, h in enumerate(('10', '01')):
        rows = sorted((r for r in records if r['history'] == h),
                      key=lambda r: sha(f"{SEED}/{r['uid']}".encode()))
        strata.append([dict(r, order='AB' if (i+j) % 2 == 0 else 'BA') for i, r in enumerate(rows)])
    return [r for pair in zip_longest(*strata) for r in pair if r is not None]


def build(runs):
    def source(key, relative):
        raw = (runs / relative).read_bytes()
        require(sha(raw) == SOURCES[key], 'changed input: ' + key)
        return raw
    audit = source('audit', 'ch4_adjacent_20261231_1019/audit.jsonl')
    table = source('retry_table', 'ch4_retry_20261231_1049/视点耗尽352集.csv')
    original = source('baseline', 'ch4_random1000_tables_20261225_1010/frozen.jsonl')
    primary = [r for r in map(json.loads, audit.splitlines()) if r['scope'] == 'main']
    reference = {r['uid']: r for r in map(json.loads, original.splitlines()) if r['kind'] == 'roster'}
    csv_rows = list(csv.DictReader(io.StringIO(table.decode('utf-8-sig'))))
    by_uid = {r['episode']: r for r in csv_rows}
    require(len(reference) == 2000 and len(primary) == len({r['uid'] for r in primary}) == 1502
            and len(csv_rows) == len(by_uid) == 352, 'input sizes')
    selected = []
    exhausted = {}
    for r in primary:
        uid = r['uid']
        ref = reference[uid]
        require((ref['index'], ref['target'], ref['failure']) ==
                (r['global_index'], r['category'], r['source_tag']) and not r.get('error'), uid)
        n = sum(t.get('end_reason') == 'station_retry_exhausted' and bool(t['actions'])
                for t in r['tracks'])
        if r['triggers'] < 2 or not n:
            continue
        row = by_uid[uid]
        exhausted[uid] = n
        history = f"{int(ref['baseline'])}{int(r['success'])}"
        require(history == row['原成功'] + row['当前成功'] and
                (int(row['视点耗尽次数']), row['日志SHA256'], row['当前终止来源'], int(row['当前步数'])) ==
                (n, r['logsha'], r['stop_source'], r['steps']), 'inconsistent screening: ' + uid)
        if history == '01' or (history == '10' and r['stop_source'] == 'budget'):
            require(history != '10' or r['steps'] == 500, 'incomplete timeout: ' + uid)
            selected.append(dict(uid=uid, global_index=r['global_index'], history=history,
                                 old_exhaustions=n, old_actions=r['action_sha256'], old_log_sha=r['logsha']))
    require(exhausted.keys() == by_uid.keys() and sum(exhausted.values()) == 772, 'screen overlap')
    return dict(frozen_at=CUT, sources=SOURCES, seed=SEED, rows=interleave(selected))


def frozen():
    data = MANIFEST.read_bytes()
    require(sha(data) == DIGEST, 'P1 roster digest changed')
    doc = json.loads(data)
    require(doc['frozen_at'] == CUT and doc['seed'] == SEED and doc['sources'] == SOURCES and
            interleave(doc['rows']) == doc['rows'], 'P1 selection drift')
    return doc


def roster(b):
    """Resolve historical paths from the same prefix only, even if new runs finish."""
    doc = frozen()
    primary = b.read(b.MAIN/'boundary_prior.json')
    primary += [b.read(f) for f in sorted(b.MAIN.glob('retained_verified_*.json'))]
    with (b.MAIN/'results.jsonl').open('rb') as f:
        primary.extend(map(json.loads, islice(f, 527)))
    lookup = {r['uid']: r for r in primary}
    refs = b.read(b.MAIN/'comparison_reference.json')
    require(len(primary) == len(lookup) == 1502 and primary[-1]['uid'] == 'mL8ThkuaVTM:74'
            and len(refs) == 2000, 'historical prefix mismatch')
    rows = []
    for meta in doc['rows']:
        uid, history = meta['uid'], meta['history']
        prior, ref = lookup[uid], refs[uid]
        require(uid == ref['episode_uid'] and
                int(ref['global_index']) == prior['global_index'] == meta['global_index'] and
                ref['target_category'] == prior['category'] and
                ref['failure_reason'] == prior['source_tag'] and
                (ref['baseline_success'], prior['success']) == tuple(map(int, history)) and
                (history != '10' or (prior['steps'] == 500 and prior['stop_source'] == 'budget')),
                'historical result: ' + uid)
        home = Path(prior['path'])
        spec = b.read(b.live.check_spec(ref))
        ident = b.read(home/'identity.json')
        out = b.read(home/'executed.json')
        require(spec['initial_fork'] is None and uid == out['uid'] == f"{ident['scene']}:{ident['row_index']}"
                and ident['episode_sha256'] == ref['canonical_sha256']
                and ident['shard_sha256'] == ref['shard_sha256'] and
                out['executed_sha256'] == prior['action_sha256'] == meta['old_actions'] and
                sha(bytes(out['actions'])) == meta['old_actions'] and
                len(out['actions']) == out['steps'] == prior['steps'] and
                out['metrics']['metrics']['success'] == prior['success'] and
                out['metrics']['metrics']['spl'] == prior['spl'] and
                b.sha(home/'active/events.jsonl') == meta['old_log_sha'], 'historical receipt: ' + uid)
        rows.append(dict(ref, history=history, tier='regression' if history == '10' else 'recovery',
                         order=meta['order'], scope='main', main_success=int(prior['success']),
                         old_run=str(home), old_actions=meta['old_actions'], old_steps=prior['steps'],
                         old_spl=prior['spl'], old_hook=prior['hook'], old_log_sha=meta['old_log_sha'],
                         old_exhaustions=meta['old_exhaustions']))
    return rows


if __name__ == '__main__':
    import sys
    data = (json.dumps(build(Path(sys.argv[1])), indent=2, allow_nan=False) + '\n').encode()
    if MANIFEST.exists():
        require(MANIFEST.read_bytes() == data, 'frozen P1 cohort differs')
    else:
        with MANIFEST.open('xb') as out:
            out.write(data)
    print(sha(data), MANIFEST)
