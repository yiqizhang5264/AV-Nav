"""Frozen direct-STOP audit. Prepare using the vlfm interpreter; run the exact CPU engine in isolation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from ch4_final_three import check, sha, call
import ch4_sector_review as sector
import ch4_assoc_review as semantic
import ch4_assoc_policy as policy
import ch4_prompt_v2 as revised

BASE = Path('/home/zyq/AV-Nav/runs')
ROOT = BASE/'ch4_hm3dv1_guard_20261225a'
SCRIPTS = Path(__file__).resolve().parent
POLICY = '861a8f8fbe95924bfb9bc8e70ebc32dc678601ec'


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    with p.open('x') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)


def serialize(body):
    return json.dumps(body, allow_nan=False).encode()


def prepare_case(w, original_success):
    d = Path(w['path'])
    check(d.resolve().is_relative_to(ROOT) and w['policy_commit']==POLICY, 'policy identity')
    launch = read(d.parent/'launch.json')
    check(launch['commit']==POLICY and launch['uid']==w['uid'], 'launch')
    events = [json.loads(l) for l in (d/'active/events.jsonl').read_bytes().splitlines() if l.strip()]
    def last(name):
        return next(e for e in reversed(events) if e['event']==name)
    stop = last('stop_approved')
    req = last('review_request')
    response = last('semantic_response')
    rawreq = last('semantic_request')
    review = last('review')
    assoc = last('association')
    check(all(e['t']==req['t'] for e in (response,rawreq,review,assoc)), 'review window')
    check(review['verdict']=='positive' and stop['plan_key']==req['views'][0]['plan_key']
          and stop['track']==req['track'] and stop['t']==w['steps']-1 and last('override')['action']==0, 'STOP')
    check(assoc['evidence']['status']=='linked', 'association')
    p = req['plan'].copy()
    p['goals'] = tuple(sector.Station(**v) for v in p['goals'])
    plan = sector.Plan(**p)
    check(plan.uid==w['uid'] and plan.track_id==req['track'], 'identity')
    files = [d/'active'/(v['name']+'.png') for v in req['views']]
    views = [dict(v,png=f.read_bytes()) for v,f in zip(req['views'],files)]
    k = len(views)
    body = sector.request(plan, stop['plan_key'], views, semantic.MODEL, prefix_order=req.get('prefix_order'))
    old = (semantic.single_request(body,plan.target) if k==1
           else semantic.variant(body,'linked_semantics',assoc['evidence']))
    check(sha(serialize(old))==rawreq['request_sha'], 'original payload mismatch: '+w['uid'])
    chat = Path(launch['chat'])
    num = int(response['answer']['id'].split('-')[-1])
    receipt = chat/('call_%03d.json'%num)
    hist = read(receipt)
    images = [sha(v['png']) for v in views]
    check(hist['reply']==response['answer'] and hist['images']==images and hist['request_sha']==rawreq['request_sha'], 'unbound call')
    check(policy.verdict(hist['reply'],old)==(review['result'],'positive'), 'old gate')
    new = revised.Controller.prepare_review(old,plan.target,k)
    check(new['messages'][0]['content'][1:]==old['messages'][0]['content'][1:]
          and new['response_format']==old['response_format'], 'inputs or decoding schema changed')
    row = dict(uid=w['uid'],index=w['global_index'],target=plan.target,views=k,t=req['t'],stop=stop['t'],
               baseline=original_success,success=w['success'],files=list(map(str,files)),images=images,
               old_receipt=str(receipt),old_request=hist['request_sha'],old_result=review['result'],
               old_tokens=hist['completion_tokens'],old_seconds=hist['seconds'],
               request_sha=sha(serialize(new)),prompt=new['messages'][0]['content'][0]['text'])
    return row,serialize(new),read(chat/'plan.json')


def cohort():
    ref = read(ROOT/'comparison_reference.json')
    ledger = (ROOT/'results.jsonl').read_bytes().splitlines()[:386]
    items = [json.loads(l) for l in ledger]
    check(len(set(w['uid'] for w in items))==386 and items[-1]['uid']=='p53SfW6mjZe:33', 'frozen ledger')
    check(all(int(ref[w['uid']]['global_index'])==w['global_index'] and w['policy_commit']==POLICY for w in items),'roster')
    picked = [w for w in items if w['stop_source'].endswith('dock')]
    check(len(picked)==39 and sum(w['success'] for w in picked)==18,'frozen direct stops')
    return picked,ref,sha(b'\n'.join(ledger))


def run(out, lane, lanes, dry, *, build=prepare_case, judge=None):
    items,ref,ledger = cohort()
    jobs=[]
    for w in items[lane::lanes]:
        row,raw,engine=build(w,ref[w['uid']]['baseline_success'])
        jobs.append((row,raw,engine))
    print('validated',len(jobs),ledger,flush=True)
    if dry:return
    run_jobs(out,lane,jobs,ledger,judge)


def run_jobs(out,lane,jobs,ledger,judge):
    path=out/('lane%d'%lane)
    path.mkdir(parents=True,exist_ok=False)
    engine=jobs[0][2]
    keys=('model','python','dtype','backend','script','threads','packages')
    check(all(all(p[k]==engine[k] for k in keys) for _,_,p in jobs),'heterogeneous engines')
    server=SCRIPTS/'ch4_local_chat.py'
    check(sha(server.read_bytes())==engine['script'] and engine['backend']=='cpu','engine')
    write(path/'cohort.json',dict(commit=subprocess.check_output(['git','-C',str(SCRIPTS),'rev-parse','HEAD'],text=True).strip(),
                                 ledger_sha=ledger,policy=POLICY,rows=[r for r,_,_ in jobs]))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',
             PYTHONPATH=str(BASE/'ch4_assoc_20261219a/cpu_mirror'),CH4_LOOPBACK_PORT='0')
    srv=path/'qwen'
    with (path/'qwen.log').open('xb') as log:
        proc=subprocess.Popen(['timeout','--kill-after=20','5400',engine['python'],'-Bu',str(server),str(srv),engine['model']],
                              env=env, stdout=log,stderr=subprocess.STDOUT)
        try:
            start=time.monotonic()
            while not (srv/'ready.json').is_file():
                check(proc.poll() is None and time.monotonic()-start<420,'service startup')
                time.sleep(1)
            plan=read(srv/'plan.json')
            check(all(plan[k]==engine[k] for k in keys),'different inference environment')
            for seq,(row,raw,_) in enumerate(jobs,1):
                reply=call(plan['port'],'/v1/chat/completions',raw,timeout=650)
                rec=read(srv/('call_%03d.json'%seq))
                check(rec['reply']==reply and rec['request_sha']==row['request_sha'] and
                      rec['images']==row['images'] and rec['seed']==rec['temperature']==0,'new receipt')
                try:
                    if judge is None:
                        answer,gate=policy.verdict(reply,json.loads(raw))
                    else:
                        answer,gate=judge(reply,json.loads(raw),row['target'])
                    error=None
                except (KeyError,ValueError,TypeError) as e:
                    answer,gate,error={},'untrusted',str(e)
                result=dict(row,seq=seq,answer=answer,gate=gate,error=error,finish=reply['choices'][0]['finish_reason'],
                            tokens=rec['completion_tokens'],seconds=rec['seconds'],input_tokens=rec['input_tokens'])
                write(path/('result_%04d.json'%row['index']),result)
                print(seq,row['uid'],row['views'],row['success'],answer.get('verdict'),gate,rec['completion_tokens'],flush=True)
        finally:
            if srv.is_dir():(srv/'release.request').touch(exist_ok=True)
            proc.wait(timeout=665)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--lane',type=int,default=0)
    parser.add_argument('--lanes',type=int,default=1)
    parser.add_argument('--dry-run',action='store_true')
    a=parser.parse_args()
    check(0<=a.lane<a.lanes<=39,'invalid lanes')
    run(a.out.resolve(),a.lane,a.lanes,a.dry_run)
