"""Score legal target evidence and review strong proposals on every registered frontier-bearing pair."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2


RUNS=Path('/home/zyq/AV-Nav/runs')
LIB=Path('/home/zyq/AV-Nav-worktrees/ch4-special407-b93fcea/research/chapter4')
HELPER=Path('/home/zyq/AV-Nav-worktrees/ch4-qwen-95e1225/research/chapter4/source_views_review.py')
DEPLOY=Path('/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b/vlfm')
ALIASES={'sofa':'couch','chair':'chair','toilet':'toilet','bed':'bed','plant':'potted plant','tv_monitor':'tv'}


def read(p):return json.loads(p.read_bytes())


def save(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)


def sha(x):return hashlib.sha256(x).hexdigest()


def classify(obs,cat,reviewer,tx,seeded,report):
    areas=obs['legal_pixels']
    legal_dets=set();strong=set();accepted=set();queries=[]
    any_yes=False
    for box in obs['boxes']:
        legal_dets.update(box['matched'])
        if box['confidence']<.8:continue
        strong.update(box['matched'])
        if not box['mask_pixels']:continue
        rgb=cv2.cvtColor(cv2.imread(obs['rgb_path']),cv2.COLOR_BGR2RGB)
        mask=(cv2.imread(box['mask_path'],cv2.IMREAD_GRAYSCALE)>0).astype('uint8')
        if sha(rgb.tobytes())!=obs['rgb_sha'] or sha(mask.tobytes())!=box['mask_sha']:raise ValueError('Frozen physical observation changed')
        contour,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        photo=cv2.drawContours(rgb.copy(),contour,-1,(255,0,0),2)
        reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=seeded(tx,173)))
        reviewer.detection_refinement(photo,ALIASES[cat])
        row=dict(tx.last)
        key=row['request_sha256'];evidence=read(report/'requests'/(key+'.json'))
        if evidence['request_sha256']!=key or evidence['jpeg_sha256']!=row['jpeg_sha256'] or evidence['prompt_sha256']!=row['prompt_sha256']:
            raise ValueError('Qwen request/response provenance mismatch')
        queries.append(dict(request=key,decision=row['parsed'],parse_ok=row['parse_ok'],matched=box['matched']))
        if row['parse_ok'] and row['parsed']=='yes':
            accepted.update(box['matched']);any_yes=True
    ids1=sorted(int(k) for k,n in areas.items() if n>0)
    ids100=sorted(int(k) for k,n in areas.items() if n>=100)
    return dict(pixels=sum(areas.values()),ids_1=ids1,ids_100=ids100,boxes=len(obs['boxes']),legal_box=sorted(legal_dets),
                strong=sorted(strong),any_yes=any_yes,accepted=sorted(accepted),queries=queries)


def summary(rows):
    result={}
    for method in ('align','route'):
        ex=[(r['actual'],r[method][-1] if r[method] else r['actual']) for r in rows if r['complete_map']]
        cost=[(r['actual'],r[method]) for r in rows if r['complete_map']]
        pairs={}
        for key in ['ids_1','ids_100','boxes','legal_box','strong','any_yes','accepted','queries']:
            pairs[key]=dict(baseline=sum(bool(a[key]) for a,b in ex),endpoint=sum(bool(b[key]) for a,b in ex),
                      gained=sum(not a[key] and bool(b[key]) for a,b in ex),lost=sum(bool(a[key]) and not b[key] for a,b in ex),
                      anytime=sum(bool(a[key]) or any(y[key] for y in path) for a,path in cost))
        pairs['pixels']=dict(increased=sum(b['pixels']>a['pixels'] for a,b in ex),decreased=sum(b['pixels']<a['pixels'] for a,b in ex),
                             equal=sum(b['pixels']==a['pixels'] for a,b in ex))
        result[method]=pairs
    return dict(intervals=len(rows),scenes=len({r['case']['uid'].split(':')[0] for r in rows}),complete_maps=sum(r['complete_map'] for r in rows),
                full_cost_pairs=sum(len(r['route'])==r['cost'] for r in rows),total_align_actions=sum(r['cost'] for r in rows),
                turns=sorted(r['cost'] for r in rows),results=result)


def main(source,out):
    root=source/'design.json';out.mkdir(parents=True,exist_ok=False);(out/'requests').mkdir()
    while not (source/'complete.json').is_file():time.sleep(5)
    design=read(root)
    if read(source/'complete.json')['design_sha']!=sha(root.read_bytes()):raise ValueError('Incomplete source')
    if subprocess.check_output(['git','-C',str(LIB),'rev-parse','HEAD'],text=True).strip()!='b93fceae382268eb4c4d833aada1a17a53209055':
        raise ValueError('Native verifier changed')
    sys.path.insert(0,str(LIB))
    from expanded_reviews import HELPER_SHA,NativeTransport,load_helper
    from view_seed_stability import SeededTransport
    helper=load_helper(HELPER,'arrival_verifier',HELPER_SHA);reviewer,parser=helper.native(DEPLOY)
    reviewer.model=helper.MODEL
    reviewer.request_kwargs={'extra_body':{'chat_template_kwargs':{'enable_thinking':False}}}
    archive=[RUNS/'ch4_live_20261211_a/near_view_reviews01/requests']
    tx=NativeTransport(helper,parser,'http://127.0.0.1:17660/v1',out/'requests',archive,
                       RUNS/'ch4_20261211_split/offline_qwen_serial.lock',False)
    rows=[]
    for c in design['cases']:
        file=source/(c['uid'].replace(':','_')+'_'+str(c['t']))/'paired.json'
        pair=read(file)
        if pair['case']!=c:raise ValueError('Changed case')
        def process(obs):return classify(obs,pair['category'],reviewer,tx,SeededTransport,out)
        rows.append(dict(case=c,category=pair['category'],complete_map=pair['goal_map']['complete'],raw_sha=sha(file.read_bytes()),cost=pair['cost'],
                         actual=process(pair['source']),align=[process(f) for f in pair['turned']],route=[process(f) for f in pair['route']]))
    regular=[r for r in rows if r['case']['arm']=='arrival']
    save(out/'summary.json',dict(design_sha=sha(root.read_bytes()),script=sha(Path(__file__).read_bytes()),seed=173,
          counts=summary(regular),rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();main(a.source,a.out)