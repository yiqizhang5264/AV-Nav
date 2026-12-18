"""Join frozen interventions and retrospective masks. No planner imports or inference."""
import argparse, csv, gzip, hashlib, json, subprocess
from collections import Counter
from pathlib import Path


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def join(y, i, key, baseline, ev):
    name = f'{i:03d}'
    d = y/'rescan'/name
    if not (d/'scan.json').exists():
        d = y/f'scan{i%2}'/name
    scan = load(d/'scan.json')
    assert scan['uid'] == key and scan['index'] == i
    assert float(baseline['success']) == 0
    t = scan['fork']
    a = dict(index=name, uid=key, label=baseline['failure_reason'], goal=baseline['target_category'],
             fork=t, events='|'.join(map(str, ev)), source=str(d.relative_to(y)),
             actions_sha=scan['action_hash'], dataset_sha=scan['dataset_hash'])
    if t is None:
        assert scan['status'] == 'no_trigger'
        return dict(a, result='no_trigger')
    v = load(d/'input.json')
    truth = load(y/'truth'/(name+'.json'))
    assert v['uid'] == truth['uid'] == key and v['fork'] == truth['t'] == t
    assert v['rgb_sha256'] == truth['rgb'] and v['mask_sha256'] == truth['mask_sha']
    assert truth['aligned'] and truth['valid_px'] >= 24
    a.update(reason='|'.join(v['why']),score=v['score'], hist=v['history_t'], rgb=v['rgb_sha256'],
             mask=v['mask_sha256'], box='|'.join(map(str,v['box_xyxy'])))
    for k in ['frame_px','box_px','mask_px','mask_hit','valid_px','valid_hit','best_hit',
              'dominant','dominant_raw','dominant_px']:
        a[k] = truth[k]
    a.update(ratio=truth['valid_hit']/truth['valid_px'], one_ratio=truth['best_hit']/truth['valid_px'])
    orig = 'repair' if (y/'repair'/name/'geometry.json').exists() else 'prior'
    size = load(y/orig/name/'geometry.json')
    a.update(size_status=size['status'], group=orig)
    if (y/'advisory'/name/'geometry.json').exists():
        assert size['status'] == 'inconsistent_size'
        a['group'] = 'advisory'
        size = load(y/'advisory'/name/'geometry.json')
    assert size['uid'] == key and size['fork'] == t and size['mask_sha256'] == v['mask_sha256']
    if size['status'] != 'ok':
        return dict(a, result=size['status'])
    tr = y/'trip'/name
    res = load(tr/'result.json')
    assert res['uid'] == key and res['fork'] == t
    trials = res['trials']
    accepted = [f for f in res['accepted_provisional'] if f['valid']]
    a.update(trip_sha=sha(tr/'result.json'), actions=res['suffix'], meters=res['travel_m'],
             collisions=res['collisions'], photos=sum('frame_t' in r for r in trials),
             valid=len(accepted), valid_t='|'.join(str(f['t']) for f in accepted),
             trials='|'.join(r['slot']+str(r['attempt'])+'@'+str(r['begin'])+'='+
                             str(r.get('failure') or r.get('outcome')) for r in trials))
    if not (tr/'review_manifest.json').exists():
        return dict(a, result=res.get('failure') or trials[-1].get('failure') or 'incomplete')
    m = load(tr/'review_manifest.json')
    assert len(accepted)==len(m['views'])==3 and m['uid']==key
    assert {v['station'] for v in m['views']}=={'A','B','C'}
    assert {v['round_id'] for v in m['views']}=={m['round_id']}
    assert {v['rgb_sha256'] for v in m['views']}=={v['rgb_sha256'] for v in accepted}
    rv = load(y/'review'/(name+'.json'))
    assert rv['parse_ok']
    a.update(verdict=rv['verdict'],round=m['round_id'])
    if rv['verdict']!='positive':
        return dict(a,result=rv['verdict'])
    dock = load(y/'dock'/name/'result.json')
    sc = load(y/'metrics'/name/'result.json')
    assert sc['uid']==dock['uid']==key and all(sc['checks'].values())
    assert sc['trip_sha256']==a['trip_sha'] and sc['dock_sha256']==sha(y/'dock'/name/'result.json')
    assert sc['baseline']['metrics']['success']==0
    a.update(termination=dock['termination'],stop=dock['stop'],handoff_t=dock['handoff_t'],
             last_t=dock['t_terminal'],total_m=dock['full_path_m'],
             **sc['variant']['metrics'])
    assert a['stop']==sc['variant']['called_stop']
    if a['termination'] not in ('stop','budget'):
        assert not a['stop'] and not a['success']
        return dict(a,result='interrupted')
    return dict(a,result='recovered' if a['success'] else 'failed')


def stats(rows):
    t = [r for r in rows if r['fork'] is not None]
    return dict(n=len(rows), trigger=len(t), frame_any=sum(r['frame_px']>0 for r in t),
                box_any=sum(r['box_px']>0 for r in t), mask_any=sum(r['mask_hit']>0 for r in t),
                valid_any=sum(r['valid_hit']>0 for r in t),
                most_one=sum(r['one_ratio']>=.5 for r in t),
                most_any=sum(r['ratio']>=.5 for r in t),
                result=Counter(r['result'] for r in rows),
                trip=sum('photos' in r for r in t), shot=sum(bool(r.get('photos')) for r in t),
                with_valid=sum(bool(r.get('valid')) for r in t),
                with_review=sum('verdict' in r for r in t))


def main():
    p=argparse.ArgumentParser()
    for k in ['root','runs','out']:
        p.add_argument(k,type=Path)
    a=p.parse_args()
    ids=load(a.root/'named_review_20261207/semantic/ids.json')
    assert len(ids)==len(set(ids))==92
    with (a.root/'data/episode_master_index.csv').open(encoding='utf-8-sig') as f:
        baseline={r['episode_uid']:r for r in csv.DictReader(f)}
    with gzip.open(a.root/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        events={q['episode_uid']:[r['policy_step'] for r in q['rows']
                if any(e['event']=='map_post_false' for e in r['events'])]
                for q in map(json.loads,f) if q['episode_uid'] in ids}
    a.out.mkdir(exist_ok=False)
    both={}
    for label,folder,selected in [('first92',a.runs,ids),
                                  ('native11',a.runs/'native11',[u for u in ids if events[u]])]:
        rows=[join(folder,ids.index(u),u,baseline[u],events[u]) for u in selected]
        if label=='native11':
            for r in rows:
                assert r['fork'] is None or r['fork'] in events[r['uid']]
                assert first[r['uid']]['actions_sha']==r['actions_sha']
        else:
            first={r['uid']:r for r in rows}
        cols=list(dict.fromkeys(k for r in rows for k in r))
        with (a.out/(label+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
            out=csv.DictWriter(f,fieldnames=cols)
            out.writeheader()
            out.writerows(rows)
        report=dict(total=stats(rows), by={})
        for group in ['goal','label','group','reason']:
            report['by'][group]={v:stats([r for r in rows if r.get(group)==v])
                                 for v in sorted({r[group] for r in rows if group in r})}
        both[label]=report
        print(label,report['total'])
    both.update(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),script=sha(Path(__file__)))
    (a.out/'summary.json').write_text(json.dumps(both,indent=2))


if __name__=='__main__':
    main()
