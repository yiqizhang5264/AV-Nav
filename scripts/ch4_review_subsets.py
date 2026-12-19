"""Offline review ablation of a *completed* three-view event. No Habitat or policy actions."""
import argparse
import base64
import dataclasses
import itertools
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from ch4_final_three import call, check, sha, strict_json
import ch4_sector_review as review


def encode(x):
    return json.dumps(x,allow_nan=False).encode()


def save(path,value):
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,allow_nan=False,ensure_ascii=False,indent=2)


def prepare(path):
    events=[json.loads(x) for x in (path/'active/events.jsonl').read_bytes().splitlines()]
    req,=[r for r in events if r['event']=='review_request']
    old,=[r['answer']for r in events if r['event']=='review_response']
    plan=review.Plan(**dict(req['plan'],goals=tuple(review.Station(**s)for s in req['plan']['goals'])))
    model=old['model']
    check(model=='Qwen/Qwen3.5-9B' and plan.target=='couch','unexpected model or goal')
    shots={}
    for src in req['views']:
        v=dict(src)
        v['png']=(path/'active'/(v['name']+'.png')).read_bytes()
        shots[v['station']]=v
    # Validate the untouched online event, including capture times and every actual pose.
    order=''.join(shots)
    check(order=='CBA' and len(plan.groups)==3 and len(req['views'])==3,'require completed CBA')
    original=review.request(plan,plan.key,list(shots.values()),model)
    parsed=review.parse(old,model,plan)
    check([x['result']for x in events if x['event']=='review']==[parsed],'online result mismatch')
    last_change=max(e['t'] for e in events if e['event']=='update' and e['info']['updated'] and e['t']<=req['t'])
    check(last_change<shots['B']['t'],'C+B needs prefix-specific reprojection')
    initial=next(e for e in events if e['event']=='exposure' and e['name']==shots['C']['name'])
    check(initial['check']['valid'] and initial['projected'],'invalid first observation')
    cases=[('fixed',label)for group in ('C','B','A','CB','CA','BA','CBA')
           for label in [''.join(p) for p in itertools.permutations(group)]]
    cases += [('at_capture','C'),('replicate','CB'),('replicate','CBA')]
    jobs=[]
    for kind,label in cases:
        subset=tuple(s for s in plan.representatives if s in label)
        # This offline subset only selects payload inputs. It is not a new geometric plan.
        test=plan if len(label)==3 else dataclasses.replace(plan,groups=subset,representatives=subset)
        views=[dict(v,plan_key=test.key) for k,v in shots.items() if k in label]
        if kind=='at_capture':
            views[0]['bbox']=initial['projected']['bbox']
        body=review.request(test,test.key,views,model)
        parts=body['messages'][0]['content']
        pairs={v['station']:parts[1+2*j:3+2*j]for j,v in enumerate(views)}
        # Only permute the validated (metadata,image) pairs presented to Qwen.
        # Never change shot times or break the association between pose and RGB.
        order_meta=[parts[0]]
        for j,s in enumerate(label,1):
            meta,png=pairs[s]
            meta=dict(json.loads(meta['text']),view=j)
            check(meta['pose']==shots[s]['pose'],'bad permutation')
            check(base64.b64decode(png['image_url']['url'].split(',')[1])==shots[s]['png'],'bad PNG')
            order_meta.extend([dict(type='text',text=json.dumps(meta,allow_nan=False)),png])
        body['messages'][0]['content']=order_meta
        if label==order and kind=='fixed':check(encode(body)==encode(original),'CBA bytes changed')
        info=dict(id=kind+'_'+label,kind=kind,order=label,ts=[shots[s]['t'] for s in label],
                  request_sha256=sha(encode(body)),prompt=parts[0]['text'],
                  metadata=[json.loads(x['text'])for x in order_meta[1::2]])
        jobs.append((info,test,encode(body)))
    return dict(original_request=req,original_answer=old,original_parsed=parsed,
                last_geometry_update=last_change,model=model),jobs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--service',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    meta,jobs=prepare(a.source)
    if not a.service:
        print(len(jobs),meta['original_parsed']['verdict'],[m['id']for m,_,_ in jobs])
        return
    check(a.output is not None and not a.output.exists(),'fresh result directory required')
    service=json.loads((a.service/'plan.json').read_bytes())['ports']['qwen']
    check((a.service/'ready.json').exists() and not (a.service/'released.json').exists(),'service unavailable')
    oldservice=json.loads((a.source.parent/'multi2/plan.json').read_bytes())['ports']['qwen']
    check(all(service[k]==oldservice[k]for k in ('cmd','model','launch_source')),'inference configuration changed')
    qport=service['port']
    check(meta['model'] in [m['id']for m in call(qport,'/v1/models')['data']],'model missing')
    a.output.mkdir()
    meta.update(command=sys.argv,python=sys.executable,version=platform.python_version(),
                inference=service,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                source_files={n:sha((a.source/n).read_bytes())for n in ['active/events.jsonl','launch.json','executed.json','identity.json']},
                inference_files={n:sha((Path(__file__).parent/n).read_bytes()) for n in
                    [Path(__file__).name,'ch4_sector_review.py','ch4_final_three.py']},
                conditions=[m for m,_,_ in jobs],temperature=0,seed=0)
    save(a.output/'protocol.json',meta)
    results=[]
    for info,plan,body in jobs:
        start=time.monotonic()
        response=call(qport,'/v1/chat/completions',body)
        save(a.output/(info['id']+'.json'),response)
        answer=review.parse(response,meta['model'],plan)
        msg=response['choices'][0]['message']['content']
        r=dict(id=info['id'],order=info['order'],kind=info['kind'],seconds=time.monotonic()-start,
               raw=strict_json(msg)['verdict'],association=answer['association'],verdict=answer['verdict'],
               answer_sha256=sha(msg.encode()),tokens=response.get('usage'),answer=answer)
        with (a.output/'results.jsonl').open('a',encoding='utf8')as f:
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
        print(r['id'],r['raw'],r['association'],r['verdict'],round(r['seconds'],2),flush=True)
        results.append(r)
    save(a.output/'complete.json',dict(conditions=len(results),seconds=sum(r['seconds']for r in results)))


if __name__=='__main__':
    main()
