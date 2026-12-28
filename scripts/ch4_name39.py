"""Isolated natural-terminal paired rerun of the frozen 39 goal-disclosed naming cases."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import ch4_guard_remaining as guard
import ch4_live92 as live
import ch4_remaining as rem
from ch4_live92 import head, read, write, require, sha
from ch4_move_lane import lines

GPUS = (0,3)
PORTS = {0:10000, 3:11000}
MAIN = rem.RUNS/'ch4_hm3dv1_guard_20261225a'
PREDECESSOR = rem.RUNS/'ch4_guard92_861a8f8_20261226a'
OFFLINE = rem.RUNS/'ch4_blind39_20261227a/visible_control'
OUT = rem.RUNS/'ch4_name39_20261227a'
POLICY = rem.RUNS/'worktrees/ch4-name39-2b2a8c5'
COMMIT = '2b2a8c5eed4e2029e02d0fe3fa6ba016f5f84a1f'
SNAP = 'b686be539768b8708ba7d00a3ef7125517bf5c294ecafdc761437723ae0ea63c'
HASHES = {**guard.HASHES,
          'ch4_name_live.py':guard.metrics.NAME_SHA,
          'ch4_assoc_policy.py':'952466a709bad8931b8664c8d9d9c4f989045f0e5b1b5ce72f9e2149dcbc0f9a',
          'ch4_blind_review.py':'425a46a0f0ce118cd0fd34f1a3cce64526dc2ffe6cebd878b674de562bc0ca5a',
          'ch4_blind_control.py':'69d4547c285b906722c8e4852ed765fa3fe12c3ad6c3ea5ac50b7dd715951adc',
          'ch4_prompt_v2.py':'f8c844a9b5e2242bd5ca933be623de344efeebae81b9b6f8f457e36f65c1ea51',
          'ch4_prompt_v2_double.txt':'8f0f8460dd1a108406662954a997af5a0100e80f6d3708f5bab700de7435d868'}
CONTROL = {}


def source():
    raw = (MAIN/'results.jsonl').read_bytes().splitlines()[:386]
    require(hashlib.sha256(b'\n'.join(raw)).hexdigest()==SNAP,'cohort changed')
    prev = [r for r in map(json.loads,raw) if r['stop_source'].endswith('dock')]
    ref = read(MAIN/'comparison_reference.json')
    rows = [ref[r['uid']] for r in prev]
    require(len({r['uid'] for r in prev})==len(prev)==39 and
            Counter((a['success'],b['baseline_success']) for a,b in zip(prev,rows))==
            {(0,1):13,(0,0):8,(1,0):7,(1,1):11}, 'roster')
    return rows, prev


def audit(rows, prev):
    import ch4_name_payload as verify
    for mod in [verify.name,verify.semantic,verify.sector]:
        require(Path(mod.__file__).resolve().parent==POLICY/'scripts','module mix')
    files = list(OFFLINE.glob('lane*/result_*.json'))
    by_id = {read(f)['uid']:f for f in files}
    require(len(files)==39 and set(by_id)=={x['uid'] for x in prev},'wrong offline set')
    audit_log = {}
    for row,x in zip(rows,prev):
        live.check_spec(row)
        uid = x['uid']
        run = Path(x['path'])
        cfg = read(run/'single_env.json')
        executed = read(run/'executed.json')
        require(x['policy_commit']==guard.GUARD and x['hook']==guard.metrics.GUARD
                and read(run/'birth.json')['control']=='live_from_reset'
                and cfg['spec_sha256']==row['spec_sha256'] and cfg['seed']==100 and cfg['budget']==500
                and executed['uid']==uid and executed['executed_sha256']==x['action_sha256']
                and executed['metrics']['success']==x['success']
                and executed['metrics']['metrics']['spl']==x['spl'], 'bad paired control '+uid)
        events = lines(run/'active/events.jsonl')
        r,a,q,reply,review = list(guard.metrics.review_calls(events))[-1]
        old,packet,images = verify.payload(run,uid,row['target_category'],r,a)
        f = by_id[uid]
        ex = read(f)
        receipt = read(f.parent/'qwen'/('call_%03d.json'%ex['seq']))
        digest = verify.digest(packet)
        require(review['verdict']=='positive' and q['t']==ex['t'] and
                old==q['request_sha']==ex['old_request'] and
                images==ex['images']==receipt['images'] and
                digest==ex['request_sha']==receipt['request_sha'] and
                verify.name.judge(receipt['reply'],packet,ex['target'])==(ex['answer'],ex['gate']),
                'offline/online packet mismatch '+uid)
        audit_log[uid] = dict(path=str(f),file_sha=sha(f),request=digest,views=len(images),t=q['t'],
                              offline_gate=ex['gate'],images=images)
        CONTROL[uid] = (executed['actions'], digest, q['t'])
    require(sum(v['views'] for v in audit_log.values())==46,'image count')
    return audit_log


def collect_naming(run,row,commit,chat,first,*,expected_hook):
    require(expected_hook==guard.metrics.NAME and commit==COMMIT,'name policy revision')
    rec = guard.metrics.collect(run,row,commit,chat,first,expected_hook=expected_hook)
    src = read(run/'birth.json')['sources']
    require(all(src.get(k)==v for k,v in HASHES.items() if k.endswith('.py'))
            and sha(POLICY/'scripts/ch4_prompt_v2_double.txt')==HASHES['ch4_prompt_v2_double.txt'],
            'source mismatch')
    events = lines(run/'active/events.jsonl')
    obs = [x['t'] for x in events if x['event']=='review_yolo']
    require(obs==list(range(rec['steps'])),'incomplete guard')
    outcome = read(run/'outcome.json')
    scores = outcome['metrics']['metrics']
    require(outcome['identity']==rec['uid'] and scores['success']==rec['success']
            and scores['spl']==rec['spl'] and outcome['metrics']['failure_reason']==rec['reason'],
            'terminal metrics mismatch')
    count = Counter(x['event'] for x in events)
    return dict(rec,policy_commit=commit,side_unknown_fraction=.005,
                sector_sha256=HASHES['ch4_sector_live.py'],guard=count['native_guard'],
                rejections=count['object_rejected'],review_yolo=len(obs),
                invalid_name_answers=rec['reviews']-count['review'])


def collect(run,row,commit,chat,first,*,expected_hook):
    rec = collect_naming(run,row,commit,chat,first,expected_hook=expected_hook)
    events = lines(run/'active/events.jsonl')
    original, expected, t = CONTROL[rec['uid']]
    actions = read(run/'executed.json')['actions']
    diff = next((i for i,(a,b) in enumerate(zip(original,actions)) if a!=b),None)
    calls = [q for q in events if q['event']=='semantic_request']
    first_review = calls[0]['t'] if calls else None
    return dict(rec,
                first_action_change=diff,first_review=first_review,old_dock_review=t,
                paired_request=any(q['request_sha']==expected for q in calls),
                divergence_before_new_review=diff is not None and (not calls or diff<first_review))


class Lane(guard.GuardLane):
    def vision_base(self):
        low = PORTS[self.gpu]
        return live.pair_port(range(low,low+798,3))


def paired(fresh, old, baseline):
    lookup = {v['uid']:dict(baseline_success=v['success'],baseline_spl=v['spl']) for v in old}
    def group(label):
        return [r for r in fresh if (lookup[r['uid']]['baseline_success'],
                baseline[r['uid']]['baseline_success']) in label]
    groups = dict(original_18=[(1,1),(1,0)],prior_regression_13=[(0,1)],both_failed_8=[(0,0)],
                  both_succeeded_11=[(1,1)],prior_rescue_7=[(1,0)])
    return dict(paired=rem.compare(fresh,lookup),vs_belief=rem.compare(fresh,baseline),
                by_group={k:rem.compare(group(v),lookup) for k,v in groups.items()},
                recovered_ids=[r['uid'] for r in fresh if r['success']>lookup[r['uid']]['baseline_success']],
                regressed_ids=[r['uid'] for r in fresh if r['success']<lookup[r['uid']]['baseline_success']],
                zero_trigger=sum(r['triggers']==0 for r in fresh),
                no_review=sum(r['reviews']==0 for r in fresh),
                exact_replayed_request=sum(r['paired_request'] for r in fresh),
                early_divergence=sum(r['divergence_before_new_review'] for r in fresh))


class Batch(live.Batch):
    slot_type = Lane
    resources = rem.Remaining.resources
    after_ready = rem.Remaining.after_ready

    def __init__(self,rows,prev):
        super().__init__(OUT,rows,GPUS)
        self.prev = prev
        self.ref = {r['episode_uid']:r for r in rows}
        self.event('batch','prepared')

    def work(self,gpu):
        # A temporary drop in GPU load is not evidence that an earlier worker has retired.
        while True:
            with self.lock:
                if not self.todo:
                    self.event(gpu,'unused')
                    return
            state = read(PREDECESSOR/'progress.json')
            stage = state['workers'][str(gpu)]['stage']
            if stage=='released':
                break
            with self.lock:
                self.event(gpu,'waiting_predecessor',prior_stage=stage,prior_done=state['verified'])
            time.sleep(60)
        super().work(gpu)

    def admit(self,slot):
        if not slot.procs:
            for _ in range(2):
                time.sleep(2)
                if not self.resources(slot,live.services.free(slot.gpu)):
                    return False
        return super().admit(slot)

    def extra_status(self,rows,stage):
        return dict(policy_commit=COMMIT,hook=guard.metrics.NAME,complete=stage=='complete',
                    **paired(rows,self.prev,self.ref))


def report(root,prev,ref):
    final = read(root/'final.json')
    require(final['complete'] and len(final['results'])==len(prev)==39,'no partial results')
    compared = []
    for a in prev:
        uid = a['uid']
        b = final['results'][uid]
        x = ref[uid]
        compared.append(dict(uid=uid,category=x['target_category'],belief=x['baseline_success'],
            before=a['success'],after=b['success'],delta_sr=b['success']-a['success'],
            spl_before=a['spl'],spl_after=b['spl'],steps_before=a['steps'],steps_after=b['steps'],
            reason_before=a['reason'],reason_after=b['reason'],stop_before=a['stop_source'],
            stop_after=b['stop_source'],first_action_change=b['first_action_change'],first_review=b['first_review'],
            paired_request=b['paired_request'],diverged_early=b['divergence_before_new_review'],
            reviews=b['reviews'],invalid=b['invalid_name_answers'],triggers=b['triggers'],
            before_path=a['path'],after_path=b['path']))
    with (root/'pairs.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(compared[0]))
        writer.writeheader()
        writer.writerows(compared)
    table = paired(list(final['results'].values()),prev,ref)
    m,g = table['paired'],table['by_group']
    with (root/'paired_report.md').open('x',encoding='utf-8') as f:
        print('# 39 回合补充对照评估\n',file=f)
        print('对照使用同一回合已存档的原策略自然终局。试验从出生点执行至 STOP 或 500 步。仅适用于所选案例。\n',file=f)
        print(f"原失败恢复 {m['recovered']}/21，其中原退化组 {g['prior_regression_13']['success']}/13，两法均失败组 {g['both_failed_8']['success']}/8。原成功保留 {g['original_18']['success']}/18，退化 {m['regressed']}/18。净变化 {m['net']:+d}。\n",file=f)
        print(f"SR {m['baseline_sr']:.2%} → {m['sr']:.2%}，SPL {m['baseline_spl']:.2%} → {m['spl']:.2%}。\n",file=f)
        print(f"未触发 {table['zero_trigger']}，未发生主动语义复核 {table['no_review']}，完全复现离线请求 {table['exact_replayed_request']}，在新策略首次复核前动作已不同或无新复核且动作不同 {table['early_divergence']}。此类差异需另行分析。\n",file=f)
        print('|回合|原成功|新成功|原步数|新步数|新终止方式|\n|---|---:|---:|---:|---:|---|',file=f)
        for r in compared:
            print('|{uid}|{before}|{after}|{steps_before}|{steps_after}|{stop_after}|'.format(**r),file=f)


def prepare():
    require(sys.executable==live.PY and Path.cwd()==guard.HERE,'wrong runtime')
    for tree in (guard.HERE,POLICY):
        require(not sp.check_output(['git','-C',str(tree),'status','--porcelain']),'dirty checkout')
    require(head(POLICY)==COMMIT and all(sha(POLICY/'scripts'/k)==v for k,v in HASHES.items()),
            'policy mismatch')
    require(sha(live.HARNESS/'services.py')==guard.HARNESS_SHA,'service harness mismatch')
    sys.path.insert(0,str(live.HARNESS))
    import services
    live.services = services
    live.POLICY,live.COMMIT,live.HOOK,live.collect = POLICY,COMMIT,guard.metrics.NAME,collect
    rem.LIMITS.update(cold_mib=22528,warm_mib=14336)
    main = read(MAIN/'queue.json')
    require(main['hook']==guard.metrics.GUARD and main['commit']==guard.GUARD and
            main['env']==live.ENV and main['voxel_m']==.15 and main['side_unknown_fraction']==.005,
            'main config')
    require(sha(rem.REG)==rem.FILES[rem.REG] and sha(rem.MASTER)==rem.FILES[rem.MASTER],'registry')
    require(read(PREDECESSOR/'queue.json')['commit']==guard.GUARD,'wrong resource predecessor')
    rows,prev = source()
    sys.path.insert(0,str(POLICY/'scripts'))
    proof = audit(rows,prev)
    meta = dict(rows=rows,commit=COMMIT,hook=live.HOOK,supervisor=head(guard.HERE),
              policy_path=str(POLICY),policy_sources=HASHES,gpus=GPUS,seed=100,
              step_budget=500,voxel_m=.15,side_unknown_fraction=.005,env=live.ENV,
              env_per_lane={g:dict(CH4_OA_GPU=str(g),CUDA_VISIBLE_DEVICES=str(g)) for g in GPUS},
              vision_port_bases=PORTS,limits=rem.LIMITS,predecessor=str(PREDECESSOR),
              source=str(MAIN),paired_commit=guard.GUARD,paired_snapshot=SNAP,offline=proof,
              registry_sha=sha(rem.REG),master_sha=sha(rem.MASTER),launcher_sha=guard.HARNESS_SHA,
              python=sys.executable,pid=os.getpid(),argv=sys.argv,started=time.time(),
              model=read(live.QREF)['model'],host=rem.machine(),
              hw=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,name,driver_version,memory.total',
                                  '--format=csv'],text=True))
    print(json.dumps(dict(count=len(rows),policy=COMMIT,previous=rem.metrics(prev),offline_verified=len(proof),
                          gdino=services.ready(14181,'gdino'),free={g:services.free(g) for g in GPUS},
                          limits=rem.LIMITS,machine=meta['host'])),flush=True)
    return rows,prev,meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    require(not OUT.exists(),'run already exists')
    rows,prev,meta = prepare()
    if args.check:
        return
    OUT.mkdir()
    write(OUT/'queue.json',meta)
    write(OUT/'paired_reference.json',prev)
    batch = Batch(rows,prev)
    batch.run()
    report(OUT,prev,batch.ref)


if __name__=='__main__':
    main()
