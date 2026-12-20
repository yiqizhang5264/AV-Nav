"""Offline, no controller callbacks. Explain lost links on a frozen, rejected set."""
import argparse
from pathlib import Path
import json
import numpy as np
import ch4_assoc as geom
from ch4_assoc_env import check, digest, load, save


def extract(a):
    records=load(a.check/'new.json')
    req,=[e for e in records['log'] if e['event']=='review_request']
    order=[(v['station'],v['t']) for v in req['views']]
    actions=load(a.run/'executed.json')['actions']
    steps=[t for _,t in order]
    events=map(json.loads,(a.run/'active/events.jsonl').read_bytes().splitlines())
    start=max(e['t'] for e in events if e['event']=='trigger' and e['track']==req['track'] and
              e['t']<=min(steps))
    return order,dict(t=start,branches={f't{t}':actions[start:t] for t in steps})


def audit(a):
    order,plan=extract(a)
    check(plan==load(a.destination/'plan.json'),'branch mismatch')
    e=load(a.destination/'poses/results.json')
    stats=load(a.check/'new.json')
    association,=[x for x in stats['log'] if x['event']=='association']
    check(association['order']==[k for k,t in order],'order')
    check(load(a.run/'identity.json')['episode_sha256']==e['episode_sha256'],'identity')
    source={x['t']:x for x in load(a.frames/'rebuild.json')['frames']}
    measured,oracle,labels,rows={},{},{},{}
    removed={name:{} for name in ('pillow','bed')}
    trace=list(map(json.loads,open(a.run/'prefix.jsonl')))
    for k,t in order:
        b=e['branches'][f't{t}']
        path=a.destination/'poses/offline_instances'/f't{t}.npz'
        check(digest(path)==b['instance_archive_sha256'] and
              b['rgb_hash']==trace[t]['pre']['rgb'],'observation mismatch')
        with np.load(path) as ar:
            gt=ar['labels']==e['instance']
            labels[k]=ar['labels']
        file=a.frames/f't{t}.npz'
        check(digest(file)==source[t]['sha256'],'changed reconstruction')
        with np.load(file) as ar:
            m,=ar['masks']
            z=ar['depth']
            valid=(z>.5)&(z<5)
            measured[k]=dict(mask=m,depth=z,f=ar['f'],pose=ar['pose'],axes=ar['axes'])
            oracle[k]=dict(measured[k],mask=gt&valid)
            counts={}
            for category,variant in removed.items():
                ids=[int(i) for i,label in b['visible_categories'].items() if label==category]
                drop=m & np.isin(labels[k],ids)
                counts[category]=int(drop.sum())
                variant[k]=dict(measured[k],mask=m&~drop)
            rows[k]=dict(t=t,pixels=int(gt.sum()),measured=int(m.sum()),
                         intersection=int((gt&m).sum()),valid_target=int((gt&valid).sum()),extras=counts)
    summary={}
    variants_by_name={'original':measured,'all_oracle':oracle}
    for k,t in order:
        variants_by_name['oracle_'+k]={**measured,k:oracle[k]}
    for category,d in removed.items():
        variants_by_name['remove_'+category]=d
        for k,t in order:
            variants_by_name['remove_'+category+'_'+k]={**measured,k:d[k]}
    for name,variants in variants_by_name.items():
        evidence,matches=geom.evaluate(variants)
        fractions={}
        for tag,pairs in matches.items():
            p,q=tag.split('__')
            x,y,u,v=pairs.T
            ids=(labels[p][y,x]==e['instance'])&(labels[q][v,u]==e['instance'])
            fractions[tag]=[int(ids.sum()),int(len(ids))]
            if name=='original':
                temporal='__'.join('ABC'[association['order'].index(key)] for key in (p,q))
                check(evidence['details'][tag]==association['evidence']['details'][temporal],'different links')
        summary[name]=dict(status=evidence['status'],edges=evidence['edges'],verified_pixel_pairs=fractions,
                           agreement={k:z['agreement'] for k,z in evidence['details'].items()})
    return dict(offline_only=True,instance=e['instance'],inputs=[digest(p) for p in
               (a.frames/'rebuild.json',a.check/'new.json',a.destination/'poses/results.json')],
               views=rows,conditions=summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ['run','frames','check','destination']:
        parser.add_argument(name,type=Path)
    parser.add_argument('--analyze',action='store_true')
    parser.add_argument('--result',type=Path,help='New file for the offline ablation summary')
    a=parser.parse_args()
    if not a.analyze:
        a.destination.mkdir(exist_ok=False)
        save(a.destination/'plan.json',extract(a)[1])
    else:
        result=audit(a)
        save(a.result or a.destination/'mask_effect.json',result)
        print(result['views'])
        for k,v in result['conditions'].items():
            print(k,v['status'],{p:round(f,4) for p,f in v['agreement'].items()})
