"""Read-only diagnosis of the original first 207 of 1908 episodes, 2026-12-24.

Run with the server VLFM Python in a dedicated worktree. The destination must
be new. Historical IDs come from the master index, not raw simulator IDs.
"""
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import ch4_assoc_policy as auth
import ch4_assoc_review as sem
import ch4_sector_review as review

R = Path('/home/zyq/AV-Nav/runs')
N = R/'ch4_hm3dv1_lend3_20261224a'
M = R/'ch4_pitch92_a8b3820_20261224a'
X = R/'ch4_native_2000_20261212_a'
MASTER = Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research/data/episode_master_index.csv')
COMMIT = '79ac5dc97085d6d259ce326c01ee10fbe83c9839'
STEP = re.compile(r'Step:\s*(\d+)\s*\|\s*Mode:\s*(.*?)\s*\|\s*Action:\s*(\d+)')
VOX = re.compile(r'self.voxel_size:\s*([\d.]+)')


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(v) for v in p.read_bytes().splitlines() if v.strip()]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def history(items, master):
    byfile = collections.defaultdict(list)
    for w in items:
        m = master[w['uid']]
        byfile[m['stdout_path']].append((int(m['stdout_first_step_line']),
                                         int(m['stdout_stats_line']), w['uid']))
    result = {}
    for fn, intervals in byfile.items():
        intervals.sort()
        k, voxels = 0, set()
        with open(fn, errors='replace') as f:
            for i, line in enumerate(f, 1):
                if 'self.voxel_size:' in line:
                    voxels.update(float(v) for v in VOX.findall(line))
                while k < len(intervals) and i >= intervals[k][1]:
                    k += 1
                if k == len(intervals) or i < intervals[k][0]:
                    continue
                hit = STEP.search(line)
                if hit:
                    result.setdefault(intervals[k][2], []).append(
                        (int(hit[1]), int(hit[3]), hit[2], i))
        assert voxels == {.25}, (fn, voxels)
    for u, seq in result.items():
        assert [a[0] for a in seq] == list(range(int(master[u]['action_print_count'])))
    assert len(result) == len(items)
    return result


def diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a,b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None)


def native(w, d, identity, current, trace, hist, idx, launch):
    if w['global_index'] not in idx:
        return None
    p = Path(read(X/'slots'/('%04d'%w['global_index'])/'native_origin.json')['folder'])
    summary = read(p/'outcome.json')
    assert summary['identity'] == w['uid'] and not summary['truncated_protocol']
    assert read(p/'identity.json')['episode_sha256'] == identity['episode_sha256']
    other = lines(p/'prefix.jsonl')
    a = [v['action'] for v in other]
    t = diff(a, current)
    obs = diff([i['pre'] for i in other], [i['pre'] for i in trace])
    z = read(p/'launch.json')
    old_size = VOX.findall((p/'worker.log').read_text(errors='replace'))
    def requests(root):
        return [(j['t'],j['request'],j['seed'],j['answer_sha256'])
                for j in lines(root/'draws.jsonl') if t is not None and j['t'] <= t] if (root/'draws.jsonl').exists() else []
    aa, bb = requests(p), requests(d)
    return dict(path=str(p), success=summary['metrics']['success'], steps=len(a),
                reason=summary['metrics']['failure_reason'], original_same_actions=a==hist,
                native_first_diff=t, first_changed_pre=obs, pre_match_through_diff=t is not None and (obs is None or obs>t),
                calls_to_fork=[len(aa),len(bb)], same_requests=[v[:3] for v in aa]==[v[:3] for v in bb],
                replies_equal=aa==bb, native_voxel=old_size[:1],
                same_policy=launch.get('policy_sha256')==z.get('policy_sha256'),
                printed_actions_matched=a==summary['actions'], runner=z['commit'])


def review_replay(d, ev):
    # Replay the actual authorization function using saved, verified replies.
    # Conflict=yes is a local veto sensitivity test, not an episode rerun.
    def one(name,t):
        records = [a for a in ev if a['event']==name and a['t']==t]
        assert len(records)==1
        return records[0]
    replay = []
    for q in (a for a in ev if a['event']=='semantic_request'):
        t = q['t']
        req = one('review_request', t)
        reply = one('semantic_response', t)['answer']
        msg = one('review', t)
        views = req['views']
        assert one('association',t)['evidence']['status']=='linked'
        images = [d/'active'/(v['name']+'.png') for v in views]
        hashes = [digest(p) for p in images]
        folder = Path(read(d.parent/'launch.json')['chat'])
        num = int(reply['id'].split('-')[-1])
        calls = [p for p in folder.glob('call_*.json') if p.stem[5:].isdigit() and int(p.stem[5:])==num]
        assert len(calls)==1
        receipt = read(calls[0])
        assert receipt['reply']==reply and receipt['request_sha']==q['request_sha'] and receipt['images']==hashes
        result = dict(t=t, target=req['plan']['target'], answer=msg['result'], verdict=msg['verdict'],
                      photos=[str(p) for p in images], receipt=str(calls[0]), sha256=hashes, views=len(views))
        if len(views)==1:
            spec = dict(name='review_1',schema=review.schema(1))
            body = sem.single_request(dict(response_format=dict(json_schema=spec),
                messages=[dict(content=[dict(type=v) for v in ['text','text','image_url']])]), result['target'])
            assert body['messages'][0]['content'][0]['text']==q['instructions']
            actual, verdict = auth.verdict(reply,body)
            assert verdict==msg['verdict'] and actual==msg['result']
            def intervene(**fields):
                sample = copy.deepcopy(reply)
                sample['choices'][0]['message']['content']=json.dumps(dict(actual,**fields))
                return auth.verdict(sample,body)[1]
            result.update(replayed=verdict, conflict_yes=intervene(conflict='yes'),
                          neutral_description=intervene(view_1='Object.', diagnostic_features='Object.',
                                                         limitations='Unspecified.', alternative='Unspecified.'))
        replay.append(result)
    return replay

def audit(w, m, ref, hist, idx):
    uid, d = w['uid'], Path(w['path'])
    launch, cfg = read(d/'launch.json'), read(d/'single_env.json')
    identity, out = read(d/'identity.json'), read(d/'executed.json')
    assert uid==out['uid']==m['episode_uid']==ref['episode_uid']
    assert (identity['scene'],identity['row_index'])==(m['scene_id'],int(m['episode_id']))
    assert w['global_index']==int(m['global_index']) and ref['dataset_row_sha256']==m['dataset_row_sha256']
    assert cfg['sha256_episode']==identity['episode_sha256']==ref['canonical_sha256']
    assert cfg['hook']=='ch4_reconcile:latest' and cfg['budget']==500 and cfg['seed']==100
    assert launch['commit']==COMMIT and lines(d/'live_slam.jsonl')[0]['effective']==.15
    assert float(m['success'])==ref['baseline_success'] and w['success']==out['metrics']['success']
    pref,ev = lines(d/'prefix.jsonl'),lines(d/'active/events.jsonl')
    def get(k):
        return [v for v in ev if v['event']==k]
    a = [v['action'] for v in pref]
    assert a==out['actions'] and len(a)==w['steps'] and hashlib.sha256(bytes(a)).hexdigest()==w['action_sha256']
    assert [v['t'] for v in pref]==[v['t'] for v in get('obs')]==list(range(len(a)))
    assert all(v['t']==v['step'] for v in get('obs'))
    assert 0 not in a[:-1] and (a[-1]==0 or len(a)==500)
    old = [v[1] for v in hist]
    t = diff(old,a)
    ov = {v['t']:v for v in get('override')}
    assert len(ov)==len(get('override')) and all(a[k]==v['action'] for k,v in ov.items())
    turns = [k for k,v in ov.items() if v['phase']=='native' and a[k] in [2,3]]
    trips = [k for k,v in ov.items() if v['phase']!='native']
    signals = {e['t']:e['info']['status'] for e in get('signal')}
    replay = review_replay(d,ev)
    stops = get('stop_approved')
    assert len(stops)==sum(v['action']==0 for v in ov.values())
    if stops:
        s = stops[0]
        req = get('review_request')[-1]
        check = get('stand_check')[-1]
        assert check['legacy']['valid'] and check['shared']['valid']
        assert a[-1]==0 and s['t']==check['t']==len(a)-1 and s['track']==req['track']
        assert replay[-1]['verdict']=='positive' and ov[len(a)-1]['phase']=='dock'
        assert all(v['plan_key']==s['plan_key'] and v['designated'] and v['valid'] and v['revalidated'] for v in req['views'])
    src = 'active' if stops else ('native' if a[-1]==0 else 'budget')
    assert (w['stop_source']==src or (src=='active' and w['stop_source'].endswith('dock')))
    log = (d/'worker.log').read_text(errors='replace')
    rep = STEP.findall(log)
    modes = {int(k):mode for k,mode,action in rep}
    native_d = re.findall(r'cur_dis_to_goal:\s*([0-9.e+-]+)',log)
    control = native(w,d,identity,a,pref,old,idx,launch)
    anchor = dict(uid=uid, index=w['global_index'],category=w['category'], orig=ref['baseline_success'],
                  success=w['success'], old_n=len(old), new_n=len(a), source=src, raw=w['reason'],
                  mode=modes.get(len(a)-1), distance=w['distance_to_goal'],
                  controller_d=(float(native_d[-1]) if native_d and src=='native' and modes.get(len(a)-1)=='navigate' else None),
                  hist_voxel=.25,current_voxel=.15, policy_diff=ref['policy_diff'],
                  first_diff=t, old_action=old[t] if t is not None and t<len(old) else None,
                  action=a[t] if t is not None and t<len(a) else None,
                  old_mode=hist[t][2] if t is not None and t<len(old) else None, new_mode=modes.get(t),
                  fork_override=t in ov, fork_phase=ov.get(t,{}).get('phase'), fork_signal=signals.get(t),
                  triggers=len(get('trigger')),first_trigger=next((v['t'] for v in get('trigger')),None),
                  first_override=min(ov, default=None), count=len(ov), trip=len(trips), turns=len(turns),
                  forward=sum(v['action']==1 for v in ov.values()),return_count=len(get('return_to_native')),
                  exposure=len(get('exposure')),approved_checks=sum(bool(z['check']['valid']) for z in get('exposure')),
                  first_native_cloud=next((v['t'] for v in get('obs') if v['native_cloud']), None),
                  switches=len(get('switched')),nreview=len(replay),review_t=','.join(str(z['t']) for z in replay),
                  native_success=(control or {}).get('success'),native_fork=(control or {}).get('native_first_diff'),
                  end_t=len(a)-1,active_path=str(d),original_path=m['stdout_path'],
                  original_start=int(m['stdout_first_step_line']),original_stats=int(m['stdout_stats_line']),
                  original_fork_line=hist[t][3] if t is not None and t<len(old) else None,
                  native_path=(control or {}).get('path'))
    important = {'trigger','override','early_confirmed','return_to_native','early_deferred','station_failure',
                 'stop_approved','review','switched','semantic_request','association','exposure','native_bound'}
    chain = [dict(line=i,**{k:v[k] for k in ('t','event','phase','action','track','reason','verdict','rid','name') if k in v})
             for i,v in enumerate(ev,1) if v['event'] in important]
    return anchor, dict(record=anchor,events=chain,review=replay,native=control,
                        actions_file_sha256=digest(d/'prefix.jsonl'),events_file_sha256=digest(d/'active/events.jsonl'))


def main(out):
    assert __debug__, 'run with assertions enabled'
    ref = read(N/'comparison_reference.json')
    exc = {w['episode_uid'] for w in read(M/'queue.json')['rows']}
    past = read(N/'carryover.json')
    latest = [json.loads(s) for s in (N/'results.jsonl').read_bytes().splitlines()[:2]]
    assert len(exc)==92 and len(past)==297 and [z['uid'] for z in latest]==['mv2HUxq3B53:10','q3zU7Yy5E5s:10']
    sample = [w for w in past+latest if w['uid'] not in exc]
    assert len(set(w['uid'] for w in sample))==len(sample)==207
    with MASTER.open(encoding='utf-8-sig') as h:
        master = {w['episode_uid']:w for w in csv.DictReader(h)}
    hist = history(sample,master)
    native_idx = set(read(X/'progress.json')['indices'])
    assert len(native_idx)==299
    data,proof = [],[]
    for w in sample:
        u = w['uid']
        a,b = audit(w,master[u],ref[u],hist[u],native_idx)
        data.append(a)
        proof.append(b)
    bad = [a for a in data if a['orig'] and not a['success']]
    assert len(bad)==27 and sum(a['orig'] for a in data)==140 and sum(a['success'] for a in data)==136
    out.mkdir(parents=True,exist_ok=False)
    save_csv(out/'cohort207.csv',data)
    save_csv(out/'regressed27.csv',bad)
    with (out/'evidence.jsonl').open('x',encoding='utf-8') as f:
        for b in proof:
            print(json.dumps(b,ensure_ascii=False),file=f)
    print('audited',len(data),'regressed',len(bad),'control',sum(a['native_success'] is not None for a in data))
    print('regression sources',collections.Counter(a['source'] for a in bad))
    print('successful matched source',collections.Counter(a['source'] for a in data if a['orig'] and a['success']))
    print('fork was override', [a['uid'] for a in bad if a['fork_override']])
    print('single-view replays',collections.Counter((z['replayed'],z['neutral_description'],z['conflict_yes']) for b in proof for z in b['review'] if z['views']==1))


if __name__=='__main__':
    main(Path(sys.argv[1]))
