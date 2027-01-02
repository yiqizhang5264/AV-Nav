"""Offline paired test: same goal-blind prompt on the review photo vs review + stop.

Only the RGBs, camera poses and bounding boxes enter recognition. This is a
retrospective decision audit. An abstention never counts as a navigation rescue.
"""
import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
import ch4_blind_review as judge
from ch4_dock_dispute import box_support
from ch4_local_chat import MODEL
from ch4_night_floor import ROOT, read, logs, digest

SOURCE=ROOT/'ch4_dock_dispute_20270102a'
OLD=ROOT/'ch4_blind39_20261227a'
AUDIT_SHA='ac20eb6cb6f574fba95773bec48bbfc5e1a61450ec629cc4e412a5ec6da7fc78'


def encode(obj):
    return json.dumps(obj, allow_nan=False).encode()


def packet(views):
    if len(views) not in (1,2):
        raise ValueError('one review, optionally followed by one independent observation')
    data=[dict(type='text',text=judge.PROMPT)]
    for i,(pose,box,image) in enumerate(views,1):
        if len(pose)!=4 or len(box)!=4 or not all(math.isfinite(n) for n in [*pose,*box]):
            raise ValueError('invalid view metadata')
        info=dict(view=i,pose=pose,bbox=box)
        url='data:image/png;base64,'+base64.b64encode(image).decode('ascii')
        data.extend([dict(type='text',text=encode(info).decode()),
                     dict(type='image_url',image_url=dict(url=url))])
    return dict(model=MODEL,messages=[dict(role='user',content=data)],
                seed=0,temperature=0,n=1,stream=False,max_tokens=192,
                chat_template_kwargs=dict(enable_thinking=False),
                response_format=dict(type='json_schema',json_schema=dict(
                    name='object_name',strict=True,schema=judge.schema())))


def load_frame(folder,name,pre):
    path=folder/(name+'.png')
    assert path.resolve().parent==folder.resolve()
    image=path.read_bytes()
    with Image.open(io.BytesIO(image)) as im:
        assert im.size==(640,480)
        rgb=im.convert('RGB').tobytes()
    assert digest(str(('|u1',(1,480,640,3))).encode()+rgb)==pre['pre']['rgb']
    return image,digest(rgb)


def material(row):
    folder=Path(row['run'])/'active'
    assert folder.resolve().is_relative_to(ROOT)
    data=(folder/'events.jsonl').read_bytes()
    assert digest(data)==row['hash']
    events=[json.loads(line) for line in data.splitlines() if line.strip()]
    req=[v for v in events if v['event']=='review_request'][-1]
    stop,=[v for v in events if v['event']=='stop_approved']
    v,=req['views']
    t=stop['t']
    assert req['track']==stop['track'] and v['plan_key']==stop['plan_key']
    assert v['t']<=req['t']==row['review']<=t==row['time'] and v['uid']==row['uid']
    obs,=[z for z in events if z['event']=='obs' and z['t']==t]
    gap=math.dist(v['pose'][:2],obs['xy'])
    if gap<.25-1e-5 or not obs['boxes']:
        return None
    hits=[]
    with np.load(folder/'stop_inputs.npz',allow_pickle=False) as frame:
        for box,_ in obs['boxes']:
            checks=[box_support(frame[k],frame,box) for k in ('historical','shared')]
            if all(x['within']>=20 and 2*x['within']>x['pixels'] for x in checks):
                hits.append(box)
    if len(hits)!=1:
        return None
    pre=logs(folder.parent/'prefix.jsonl')
    assert pre[t]['t']==t and pre[t]['action']==0 and pre[v['t']]['t']==v['t']
    img,sha=load_frame(folder,v['name'],pre[v['t']])
    assert sha==v['rgb_sha256']
    last,_=load_frame(folder,'stop',pre[t])
    assert img!=last
    meta=dict(uid=row['uid'],version=row['version'],category=row['category'],gap=gap,
              t1=v['t'],t2=t,target=req['plan']['target'],run=row['run'],
              images=[digest(img),digest(last)],stop_boxes=len(obs['boxes']))
    assert judge.canonical(meta['target']) is not None
    return meta,[(v['pose'],v['bbox'],img),([*obs['xy'],obs['yaw'],obs['pitch']],hits[0],last)]


def match_controls(cases,controls):
    # Preselect successes for stress testing, not to estimate the population.
    # Optimal 1-D assignment in each stratum, with exact class and version.
    from scipy.optimize import linear_sum_assignment
    chosen=[]
    for key in sorted(set((a['category'],a['version']) for a in cases)):
        def group(items):
            return sorted([a for a in items if (a['category'],a['version'])==key],key=lambda a:a['uid'])
        x,y=group(cases),group(controls)
        if len(y)<len(x):
            raise ValueError('insufficient matched controls')
        a,b=linear_sum_assignment([[abs(i['gap']-j['gap']) for j in y] for i in x])
        chosen.extend((x[u]['uid'],y[v]['uid']) for u,v in zip(a,b))
    return chosen


def cohort():
    assert read(SOURCE/'manifest.json')['cohort']==AUDIT_SHA
    rows=logs(SOURCE/'audit.jsonl')
    flagged=[r for r in rows if r['evidence']['reason']=='request_check']
    strata={(r['category'],r['version']) for r in flagged}
    by_id={}
    cases,controls=[],[]
    for r in rows:
        flag=r['evidence']['reason']=='request_check'
        if not flag and (not r['success'] or r['negative'] or r['views']!=1
                         or (r['category'],r['version']) not in strata):
            continue
        m=material(r)
        if not m:
            assert not flag
            continue
        meta,images=m
        meta.update(group='conflict' if flag else 'success_control',success=r['success'],
                    baseline=r['baseline'])
        (cases if flag else controls).append(meta)
        by_id[meta['uid']]=(meta,images)
        time.sleep(.03)
    pairs=match_controls(cases,controls)
    assert len(pairs)==len(flagged)==7
    tasks=[]
    for i,pair in enumerate(pairs):
        for uid in pair:
            meta,images=by_id[uid]
            for n in (1,2):
                raw=encode(packet(images[:n]))
                tasks.append((dict(meta,pair=i,views=n,request_sha=digest(raw)),raw))
    return pairs,tasks


def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=1)


def enough():
    mem=next(int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines()
             if s.startswith('MemAvailable:'))/2**20
    return mem>180 and os.getloadavg()[0]<65


def infer(folder,prepare=material):
    from ch4_local_chat import Engine
    from importlib.metadata import version
    import sys
    assert not os.environ.get('CUDA_VISIBLE_DEVICES','') and os.nice(0)>=15
    info=read(folder/'plan.json')
    old=read(OLD/'lane0/qwen/plan.json')
    assert old['backend']=='cpu' and sys.executable==old['python']
    assert digest(Path(__file__).with_name('ch4_local_chat.py').read_bytes())==old['script']
    assert {k:version(k) for k in old['packages']}==old['packages']
    assert Path(old['model']).is_dir()
    cached={read(p)['request_sha']:p for p in OLD.glob('lane*/qwen/call_*.json')}
    engine=None
    for i,row in enumerate(info['rows']):
        out=folder/f'result_{i:02d}.json'
        if out.exists():
            assert read(out)['request_sha']==row['request_sha']
            continue
        if not enough():
            print('yield_resources',i,flush=True)
            return
        src=next(x for x in logs(SOURCE/'audit.jsonl') if x['uid']==row['uid'])
        meta,images=prepare(src)
        raw=encode(packet(images[:row['views']]))
        assert digest(raw)==row['request_sha']
        prev=cached.get(row['request_sha'])
        local=folder/f'call_{i:02d}.json'
        if local.exists() or prev:
            rec=read(prev or local)
        else:
            if engine is None:
                engine=Engine(old['model'])
            rec=engine.generate(raw,i)
            save(local,rec)
        assert rec['request_sha']==row['request_sha'] and rec['images']==row['images'][:row['views']]
        assert rec['temperature']==rec['seed']==0
        try:
            ans,gate=judge.judge(rec['reply'],json.loads(raw),meta['target'])
            error=None
        except (ValueError,KeyError,TypeError,AssertionError,RuntimeError,IndexError) as exc:
            ans,gate,error=None,'untrusted',repr(exc)
        save(out,dict(row,gate=gate,answer=ans,error=error,receipt=str(prev or local),
                      reused=bool(prev),seconds=rec['seconds'],tokens=rec['completion_tokens']))
        print(i,row['uid'],row['views'],gate,flush=True)
    print('complete',len(info['rows']),flush=True)


def main(folder,run):
    import fcntl
    if folder.parent!=ROOT or not folder.name.startswith('ch4_dispute_blind_'):
        raise ValueError('dedicated output directory required')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if not run:
        pairs,tasks=cohort()
        folder.mkdir()
        save(folder/'plan.json',dict(commit=commit,cohort=AUDIT_SHA,pairs=pairs,rows=[r for r,_ in tasks],
                                   prompt=judge.PROMPT,threads=4,environment=read(OLD/'lane0/qwen/plan.json')))
        print('ready',len(tasks),pairs)
        return
    with (folder/'lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=read(folder/'plan.json')
        assert plan['commit']==commit and int(os.environ['OMP_NUM_THREADS'])==plan['threads']
        infer(folder)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--run',action='store_true')
    opt=ap.parse_args()
    main(opt.folder.resolve(),opt.run)
