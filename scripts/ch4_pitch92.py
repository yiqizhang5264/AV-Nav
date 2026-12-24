"""Run an unforced, paired 92-episode re-evaluation. Keep the policy checkout read-only.

Each isolated trial owns its services. Identifiers come from the fixed original
inventory. Historical outcomes are consumed only by this separate supervisor.
"""
import argparse
from collections import Counter
import csv
from io import StringIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
import traceback

import ch4_live92 as b
from ch4_live92 import read, write, sha, require
from ch4_live92_metrics import PITCH, PITCH_SHA, collect
import ch4_region_pair as audit

BASE=b.AV/'runs'
POLICY=BASE/'worktrees/ch4-kv-a8b3820'
COMMIT='a8b38200253ae6eeea3bfffca508b2488ef9cd2c'
HERE=Path(__file__).resolve().parent.parent
A=BASE/'ch4_reconcile92_20261220a'
B=BASE/'ch4_reconcile92_side005_20261220a'
C=BASE/'ch4_reconcile92_side005_gpu13_20261221a'
PEER=BASE/'ch4_hm3dv1_lend3_20261224a'
CANARY=BASE/'ch4_key_pitch_reset_a8b3820'
MASTER=b.AV.parent/'BeliefMapNav-repro/beliefmapnav_failure_research/data/episode_master_index.csv'
PINS={
    MASTER:'e64d62bb73ea504380fa39559595130850f6de70e2420a2172d191627a88dc19',
    A/'results.jsonl':'efc66e8252538a3f4632dc497a963945a4760e254a4b6dff9b13fbbbbeb1c3be',
    B/'boundary_verified.json':'e4ab590b6d5b3254ca54d6911c6b1f1e654a7b5ffad11d97c631315af8e74120',
    B/'results.jsonl':'92d7d5f8ccc38820fbf661b23ba392aa24cb7ada3044314434fb1b06bf5bef94',
    C/'results.jsonl':'669449eac5b19faef0f3a6633b19b0de0f8abbf83ebcbdf6e3b00acd2689b27d',
}
# GPU 3 replaces a released worker. Sample >=16.25 GiB three times, with
# >=17 GiB at dispatch. The pinned trial also gates before/after loading.
LIMITS={3:16640,1:18432,0:22528,2:24576}


def assert_policy():
    require(b.head(POLICY)==COMMIT and sha(POLICY/'scripts/ch4_key_view.py')==PITCH_SHA
            and not sp.check_output(['git','-C',str(POLICY),'status','--porcelain','--untracked-files=no']),
            'policy checkout changed')


def inventory():
    assert_policy()
    for p,h in PINS.items():
        require(sha(p)==h,'reference drift '+str(p))
    rows=b.inventory(A)
    with MASTER.open(encoding='utf-8-sig',newline='') as src:
        master={v['episode_uid']:v for v in csv.DictReader(src)}
    def batch(path):
        return list(map(json.loads,(path/'results.jsonl').read_bytes().splitlines()))
    strict=batch(A)+[read(B/'boundary_verified.json')]
    relaxed=batch(B)+batch(C)
    require(len(strict)==14 and len(relaxed)==78,'threshold counts')
    prior={o['uid']:dict(o,side_unknown_fraction=o.get('side_unknown_fraction',0.0))
           for o in strict+relaxed}
    require(len(master)==2000 and len(prior)==len(rows)==len({v['spec'] for v in rows})
            and sum(r['success'] for r in prior.values())==41,'reference set')
    require(Counter(r['side_unknown_fraction'] for r in prior.values())=={0.:14,.005:78},'groups')
    for row in rows:
        uid=row['episode_uid']
        ref=prior[uid]
        raw=master[uid]
        run=Path(ref['path'])
        out=read(run/'executed.json')
        require(int(raw['success'])==0 and all(row[k]==raw[k] for k in
                ('global_index','dataset_row_sha256','target_category','failure_reason'))
                and ref['global_index']==int(row['global_index']) and ref['hook']==b.LATEST
                and read(run/'single_env.json')['spec_sha256']==row['spec_sha256']
                and read(run/'exit.json')['returncode']==0 and out['uid']==uid
                and out['executed_sha256']==ref['action_sha256'] and out['steps']==ref['steps']
                and out['metrics']['success']==ref['success']
                and out['metrics']['metrics']['spl']==ref['spl'], 'bad reference '+uid)
    return rows,prior


def verify(path,row):
    trial=read(path/'trial.json')
    run=path/'run'
    require(trial['commit']==COMMIT and trial['uid']==row['episode_uid']
            and trial['spec_sha256']==row['spec_sha256'] and trial['hook']==PITCH
            and trial['env']==b.ENV and trial['episode_sha256']==row['canonical_sha256']
            and trial['shard_sha256']==row['shard_sha256'] and trial['hook_sha256']==PITCH_SHA,
            'attempt identity')
    chat,=list((path/'services').glob('gpu*/qwen'))
    rec=collect(run,row,COMMIT,chat,1,expected_hook=PITCH)
    proto,summary,trace=audit.run_info(path)
    require(proto['review_budget']==96 and proto['voxel_m']==.15 and
            summary['uid']==rec['uid'] and summary['metrics']['success']==rec['success']
            and 0<=rec['spl']<=rec['success'] and summary['steps']==rec['steps'],
            'terminal verification')
    birth=read(run/'birth.json')
    require(birth['sources']==read(CANARY/'run/birth.json')['sources'],'different active source')
    for src in ('ch4_key_view.py','ch4_assoc_policy.py','ch4_sector_live.py','ch4_reconcile.py'):
        require(birth['sources'][src]==sha(POLICY/'scripts'/src),'changed '+src)
    events=audit.rows(run/'active/events.jsonl')
    looks=[e['t'] for e in events if e['event']=='dock_projection' and e['action'] is not None]
    require(all(trace[t]['action'] in (4,5) for t in looks),'pitch action')
    return dict(rec,gpu=trial['gpu'],path=str(run),global_index=int(row['global_index']),
                category=row['target_category'],source_tag=row['failure_reason'],
                policy_diff=int(row['policy_diff']),pitch_steps=looks,path_m=summary['path_m'],
                events_sha256=summary['sha256_events'],occlusion=summary['events'].get('occlusion_cue',0),
                commit=COMMIT,spec_sha256=row['spec_sha256'],episode_sha256=row['canonical_sha256'])


def stats(results,prior):
    n=len(results)
    require(len({x['uid'] for x in results})==n,'duplicate result')
    pairs=Counter((prior[x['uid']]['success'],x['success']) for x in results)
    tot=sum(x['success'] for x in results)
    new=math.fsum(x['spl'] for x in results)
    old=math.fsum(prior[x['uid']]['spl'] for x in results)
    net=pairs[0,1]-pairs[1,0]
    return dict(verified=n,success=tot,failed=n-tot,previous_success=tot-net,
        retained=pairs[1,1],newly_recovered=pairs[0,1],regressed=pairs[1,0],both_failed=pairs[0,0],
        net=net,sr=tot/n if n else None,previous_sr=(tot-net)/n if n else None,
        sr_change_pp=100*net/n if n else None,spl=new/n if n else None,
        previous_spl=old/n if n else None,spl_change_pp=100*(new-old)/n if n else None,
        pitch_episodes=sum(bool(x['pitch_steps']) for x in results),
        zero_trigger=sum(x['triggers']==0 for x in results),
        occlusion_episodes=sum(x['occlusion']>0 for x in results))


def paired(rows,results,prior):
    buf=StringIO()
    w=csv.writer(buf)
    w.writerow('uid global_index target original_failure previous_unknown_fraction previous_success previous_spl new_success new_spl transition steps triggers pitch_steps stop_source reason version_mismatch previous_path new_path'.split())
    for row in rows:
        uid=row['episode_uid']
        p=prior[uid]
        q=results.get(uid)
        w.writerow([uid,row['global_index'],row['target_category'],row['failure_reason'],
                    p['side_unknown_fraction'],p['success'],p['spl']]+
                   ([q['success'],q['spl'],str(p['success'])+'->'+str(q['success']),q['steps'],
                     q['triggers'],json.dumps(q['pitch_steps']),q['stop_source'],q['reason']]
                    if q else ['','','pending','','','','',''])+
                   [row['policy_diff'],p['path'],q['path'] if q else ''])
    return buf.getvalue()


def report(results,prior):
    sample=list(results.values())
    groups={'all':sample, 'previous_strict':[x for x in sample if prior[x['uid']]['side_unknown_fraction']==0],
            'previous_005':[x for x in sample if prior[x['uid']]['side_unknown_fraction']==.005],
            'same_original_policy':[x for x in sample if x['policy_diff']==0]}
    for field in ('source_tag','category'):
        for key in sorted({x[field] for x in sample}):
            groups[field+'_'+key]=[x for x in sample if x[field]==key]
    return {k:stats(r,prior) for k,r in groups.items()}


def markdown(groups):
    lines=['# HM3Dv1 原始失败样本配对重评','',
        '本批 92 集均来自原始失败记录。旧版 41 集成功。以下只统计已经核验的配对，待评记录不计入失败。','',
        '| 子集 | 完成 | 旧版成功 | 新版成功 | 保持成功 | 新增成功 | 退化 | 两版都失败 | 旧 SPL | 新 SPL |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,g in groups.items():
        if g['verified']:
            lines.append('| '+name+' | '+' | '.join(str(g[k]) for k in ('verified','previous_success','success',
                        'retained','newly_recovered','regressed','both_failed'))+
                        ' | {:.2%} | {:.2%} |'.format(g['previous_spl'],g['spl']))
    lines.extend(['','旧版前 14 集使用严格边带阈值，后 78 集使用 0.5%。新版启用关键特征可见性及自适应俯仰等改动。',
                  '配对比较衡量整版变化。已用于开发的样本也在内，无法据此推算全量 SR 增益或分离俯仰校正的贡献。',
                  'same_original_policy 单列排除历史策略版本不同的一集。详见 [逐集对照](paired.csv)。'])
    return '\n'.join(lines)+'\n'

def terminal_evidence(run):
    if any((run/p).exists() for p in ('outcome.json','executed.json')):
        return True
    f=run/'final_result.txt'
    if f.exists() and f.stat().st_size:
        return True
    trace=run/'prefix.jsonl'
    if trace.exists():
        try:
            r=audit.rows(trace)
            return len(r)>=500 or any(x['action']==0 for x in r)
        except (KeyError,ValueError):
            return True
    return False


def save_text(p,s):
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(s,encoding='utf-8')
    tmp.replace(p)


def encoded(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n'


def attempt_dir(root,row):
    return root/'episodes'/Path(row['spec']).stem


def existing(folder):
    return sorted(f for f in folder.glob('attempt_[0-9][0-9]') if f.is_dir())


def running(pid,path):
    try:
        args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\x00')
        return os.fsencode(path) in args
    except FileNotFoundError:
        return False


def transfer_proof(peer,root):
    token=peer/'released_gpu3.json'
    if not token.exists():return None
    data=read(token)
    lane=data['lane']
    require(lane in ('3b',3) and data['target']==str(root),'transfer identity')
    receipt=peer/f'retained_verified_{lane}.json'
    require(sha(receipt)==data['receipt'],'terminal digest')
    old=read(receipt)
    status=read(peer/'progress.json')['workers'][str(lane)]
    require(old['gpu']==3 and old['uid']==data['uid']==status['uid'] and
            status['stage']=='released_to_pitch' and
            read(peer/f'retained_exit_{lane}.json')['status']==0,'GPU 3 not released')
    return data


def resources():
    ram=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()
             if s.startswith('MemAvailable:'))/2**20
    disk=shutil.disk_usage(BASE).free/2**30
    load=os.getloadavg()[0]
    raw=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                         '--format=csv,noheader,nounits'],text=True,timeout=20)
    usage={k:(free,busy) for k,free,busy in (map(int,line.split(',')) for line in raw.splitlines())}
    peer=read(PEER/'progress.json')
    now=time.time()
    lanes={g:[] for g in LIMITS}
    for w in peer['workers'].values():
        if w.get('physical_gpu') in lanes and w['stage']=='running':
            lanes[w['physical_gpu']].append(round(now-w['t']))
    return dict(t=now,ram_gib=ram,disk_gib=disk,load=load,gpus=usage,peer_worker_ages=lanes,
                transfer=transfer_proof(PEER,BASE/'ch4_pitch92_a8b3820_20261224a'))


def ready(g,r,count):
    return count>=3 and eligible(g,r) and (g!=3 or r['gpus'][g][0]>=17408)


def eligible(g,r):
    if g==3 and not r.get('transfer'):return False
    free,busy=r['gpus'].get(g,(0,100))
    ages=r['peer_worker_ages'][g]
    # Do not start on top of two existing workers, during peer startup, or
    # during a brief memory release between episodes on a shared device.
    return (r['ram_gib']>=72 and r['disk_gib']>=180 and r['load']<105 and
            free>=LIMITS[g] and busy<98 and len(ages)<2 and
            (min(ages)>=90 if ages else free>=32768))


def supervise(root,rows,prior):
    import fcntl
    lock=(root/'scheduler.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(sha(root/'roster.csv')==b.ROSTER,'wrong batch folder')
    doc=dict(rows=rows,policy=COMMIT,hook=PITCH,hook_sha256=PITCH_SHA,roster_sha=b.ROSTER,
             reference_sha={str(k):v for k,v in PINS.items()},references=prior)
    snap=root/'queue.json'
    if snap.exists():
        require(read(snap)==doc,'manifest changed')
    else:
        write(snap,doc)
    if (root/'final.json').exists():
        require(read(root/'final.json')['complete'],'unexpected final record')
        return
    def event(kind,**details):
        message=json.dumps(dict(t=time.time(),event=kind,**details))
        with (root/'events.jsonl').open('a') as h:h.write(message+'\n')
        print(message,flush=True)
    event('supervisor',pid=os.getpid(),revision=b.head(HERE),policy=COMMIT)
    results,held,children,attempts,quarantine={},{},{},{},{}
    cooldown={g:0. for g in LIMITS}
    streak=Counter()
    last_start=0.
    for row in rows:
        uid=row['episode_uid']
        paths=existing(attempt_dir(root,row))
        attempts[uid]=len(paths)
        for number,path in enumerate(paths,1):
            require(path.name==f'attempt_{number:02d}','attempt gap')
            if number<len(paths):
                require((path/'retry.json').is_file() and not terminal_evidence(path/'run'),'ambiguous retry')
        if paths:
            path=paths[-1]
            if (path/'retry.json').is_file() and not terminal_evidence(path/'run') and len(paths)<3:
                continue
            if not (path/'trial.json').exists():
                quarantine[uid]=str(path)+' unknown launch, inspect manually'
                continue
            trial=read(path/'trial.json')
            require(trial['uid']==uid and trial['commit']==COMMIT,'attempt mismatch')
            held[uid]=(row,path,trial['gpu'],trial['started'])
    last_count=-1
    last_error=''
    while True:
        for uid,(row,path,g,started) in list(held.items()):
            child=children.get(uid)
            if child and child.poll() is None:
                continue
            end=path/'exit.json'
            if not end.exists():
                if not child and running(read(path/'trial.json')['pid'],path):
                    continue
                if time.time()-started<45:continue
                quarantine[uid]=str(path)+' lost trial process, inspect before retry'
            else:
                try:
                    state=read(end)
                    if not state['terminal'] and not terminal_evidence(path/'run') and attempts[uid]<3:
                        if not (path/'retry.json').exists():
                            write(path/'retry.json',state)
                        cooldown[g]=time.time()+180
                        event('nonterminal_retry',uid=uid,path=str(path),error=state.get('error'))
                    else:
                        rec=verify(path,row)
                        if (path/'verified.json').exists():
                            require(read(path/'verified.json')==rec,'saved metrics drift')
                        else:
                            write(path/'verified.json',rec)
                        results[uid]=rec
                        event('verified',uid=uid,steps=rec['steps'],success=rec['success'],gpu=g)
                except Exception as err:
                    quarantine[uid]=str(path)+' '+repr(err)
                    event('audit_error',uid=uid,path=str(path),error=traceback.format_exc())
            held.pop(uid)
            children.pop(uid,None)
        pending=[v for v in rows if v['episode_uid'] not in results and
                 v['episode_uid'] not in held and v['episode_uid'] not in quarantine]
        pending.sort(key=lambda v:attempts[v['episode_uid']])
        now=time.time()
        busy={x[2] for x in held.values()}
        resource=None
        try:
            resource=resources()
            last_error=''
        except Exception as exc:
            if repr(exc)!=last_error:event('waiting_resources',reason=repr(exc))
            last_error=repr(exc)
        for gpu in LIMITS:
            if gpu not in busy and resource and eligible(gpu,resource) and now>=cooldown[gpu]:
                streak[gpu]+=1
            else:
                streak[gpu]=0
        choices=[g for g in LIMITS if resource and ready(g,resource,streak[g])]
        if pending and len(held)<3 and choices and now-last_start>=90 and not (root/'drain').exists():
            g=choices[0]
            row=pending[0]
            uid=row['episode_uid']
            assert_policy()
            spec=b.check_spec(row)
            path=attempt_dir(root,row)/('attempt_%02d'%(attempts[uid]+1))
            path.parent.mkdir(exist_ok=True,parents=True)
            require(not path.exists(),'attempt already exists')
            cmd=[b.PY,'-Bu','scripts/ch4_occlusion_trial.py',str(path),'--spec',str(spec),
                 '--gpu',str(g),'--key-view']
            with path.with_suffix('.log').open('xb') as log:
                p=sp.Popen(cmd,cwd=POLICY,stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL,start_new_session=True)
            pending.pop(0)
            held[uid]=(row,path,g,now)
            children[uid]=p
            attempts[uid]+=1
            last_start=now
            streak[g]=0
            event('started',uid=uid,path=str(path),gpu=g,pid=p.pid,free_mib=resource['gpus'][g][0])
        workers={}
        for uid,(row,path,g,t0) in held.items():
            trace=path/'run/prefix.jsonl'
            steps=sum(1 for _ in trace.open('rb')) if trace.exists() else 0
            workers[uid]=dict(gpu=g,path=str(path),steps=steps,started=t0)
        groups=report(results,prior)
        if last_count!=len(results):
            save_text(root/'paired.csv','\ufeff'+paired(rows,results,prior))
            save_text(root/'results.jsonl',''.join(json.dumps(r)+'\n' for r in results.values()))
            save_text(root/'report.md',markdown(groups))
            last_count=len(results)
        done=len(results)==len(rows)
        state=dict(updated=now,pid=os.getpid(),supervisor=b.head(HERE),policy=COMMIT,complete=done,
                   total=len(rows),prior_success=41,workers=workers,pending=len(pending),issues=quarantine,
                   resource=resource,waiting_error=last_error,groups=groups,**groups['all'])
        save_text(root/'progress.json',encoded(state))
        if done:
            write(root/'final.json',dict(state,results=results))
            event('complete',**groups['all'])
            return
        if not held and (not pending or (root/'drain').exists()):
            event('paused',issues=quarantine)
            return
        time.sleep(20)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    require(b.PY==sys.executable and HERE!=POLICY,'separate supervisor required')
    rows,old=inventory()
    if args.check:
        # Diagnostic only. No pilot record enters the new batch.
        sample=verify(CANARY,next(v for v in rows if v['episode_uid']==read(CANARY/'trial.json')['uid']))
        print('inventory',len(rows),'previous',sum(x['success'] for x in old.values()),
              'excluded canary check',sample['uid'],sample['pitch_steps'],sample['success'])
        print(resources())
    else:
        supervise(args.root.resolve(),rows,old)
