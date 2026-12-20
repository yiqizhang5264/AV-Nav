"""Paired ablation. Fixed photos, order, approximate boxes, camera poses and category.
Only correspondence metadata and/or the responsibility assigned to the reviewer change.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
from ch4_final_three import sha, call, check, strict_json
from ch4_framing_review import make
from ch4_assoc import evaluate, frame

MODEL='Qwen/Qwen3.5-9B'
ARMS=('original','with_matches','category_only','linked_semantics')


def metadata(result):
    check(result['status']=='linked','no valid track')
    pairs=[]
    for key,value in result['edges'].items():
        if value!='pass':
            continue
        a,b=key.split('__')
        d,e=[result['details'][k] for k in (key,b+'__'+a)]
        pairs.append(dict(views=[1+'ABC'.index(c) for c in (a,b)],
                          matched_cells_min=min(d['matched_voxels'],e['matched_voxels']),
                          agreement_min=round(min(d['agreement'],e['agreement']),3)))
    return (' Independent RGB-D correspondences between the indicated regions, after bidirectional '
            'depth and mask checks, are listed below. For each view pair these are the lower of '
            'the two counts of matching 5 cm cells and the lower fraction of depth-matched pixels '
            'in the other mask. This fallible evidence concerns spatial correspondence only, '
            'not the category. '+json.dumps(pairs))


def single_request(original,target):
    """One validated RGB, pose and measured box. History never enters the prompt."""
    body=copy.deepcopy(original)
    spec=body['response_format']['json_schema']
    parts=body['messages'][0]['content']
    check(spec['name']=='review_1' and len(body['messages'])==1 and
          [p['type'] for p in parts]==['text','text','image_url'],'single view composition')
    parts[0]['text']=(
        f'Inspect the object in the indicated box for category {target} in this one RGB image. '
        'The box is in pixel left, top, right, bottom order. Use context to distinguish adjacent '
        'objects. Describe the visible object in view_1, its distinctive parts in diagnostic_features, '
        'the strongest alternative and the limitations. Judge only from visible structure. '
        'Use basis target_parts and verdict positive only when identifying features clearly support '
        'the target. Use other_parts and negative only if the indicated object is clearly a different '
        'category. If the region mixes competing objects or cues, set conflict to yes. '
        'For conflict, ambiguous identity or insufficient parts, use uncertain and unknown. '
        'Do not infer other views, robot actions or navigation success.')
    props=spec['schema']['properties']
    del props['association']
    props['basis']=dict(type='string',enum=['target_parts','other_parts','uncertain'])
    props['conflict']=dict(type='string',enum=['yes','no'])
    props['verdict']=props.pop('verdict')
    spec['schema']['required']=list(props)
    spec['name']='active_single'
    return body


def variant(original,arm,result):
    check(arm in ARMS,'arm')
    body=copy.deepcopy(original)
    parts=body['messages'][0]['content']
    schema=body['response_format']['json_schema']['schema']
    if arm in ('category_only','linked_semantics'):
        text=parts[0]['text']
        prefix=text.index('Check the same physical instance')
        suffix=text.index(' Describe visible evidence')
        text=text[:prefix]+('Judge category and diagnostic parts only. Spatial association is handled '
            'outside this review. Use complementary features, never majority voting. Partial views '
            'may be inconclusive. Distinguish nearby objects from features in the indicated region. '
            'If clear category evidence conflicts across views, set conflict to yes and return unknown.')+text[suffix:]
        parts[0]['text']=text
        props=schema['properties']
        del props['association']
        props['conflict']=dict(type='string',enum=['yes','no'])
        props['verdict']=props.pop('verdict')
        schema['required']=list(props)
    if arm in ('linked_semantics','with_matches'):
        parts[0]['text']+=metadata(result)
    check(parts[1:]==original['messages'][0]['content'][1:],'photos or metadata changed')
    return body


def parse(reply,body):
    check(reply['model']==MODEL and len(reply['choices'])==1,'model')
    choice=reply['choices'][0]
    check(choice['finish_reason']=='stop','incomplete')
    answer=strict_json(choice['message']['content'])
    schema=body['response_format']['json_schema']['schema']
    check(set(answer)==set(schema['properties']),'keys')
    for k,prop in schema['properties'].items():
        val=answer[k]
        check(type(val)==str and val.strip() and ('enum' not in prop or val in prop['enum']),'value')
    if answer.get('conflict')=='yes' or answer.get('association') in ('different','uncertain'):
        return answer,'unknown'
    return answer,answer['verdict']


def prepare(probe,capture,baseline):
    plan,views,raw=make(probe,MODEL)
    historical=json.loads(baseline.read_bytes())
    info=json.loads((capture/'capture.json').read_bytes())
    check([v['station'] for v in views]==list('ABC'),'order')
    check(sha(raw)==historical['request_sha256']==info['request_sha'],'different request')
    check(views==historical['views'],'source')
    frames={}
    for v in views:
        k=v['station']
        m=info['views'][k]
        path=capture/(k+'.npz')
        f=frame(path)
        with np.load(path,allow_pickle=False) as arr:
            check(sha(arr['rgb'].tobytes())==m['rgb']==v['rgb_sha256'] and m['t']==int(arr['t'])==v['t'],'time')
        check(m['surface'] and sha(f['depth'].tobytes())==m['depth_sha'] and
              sha(f['mask'].tobytes())==m['mask_sha'],'unverified input')
        frames[k]=f
    g=evaluate(frames)[0]
    saved=json.loads(raw)
    old=parse(historical['reply'],saved)
    return g,saved,dict(request=sha(raw),prior=old,images=[v['rgb_sha256'] for v in views])


def experiment(args):
    args.out.mkdir(exist_ok=False)
    for case,prev in [('09','05'),('05','03')]:
        g,original,header=prepare(args.pose/('probe'+case),args.inputs/('cap'+case),args.pose/('qwen'+prev)/'review.json')
        info=dict(header,geometry=g)
        (args.out/(case+'_inputs.json')).write_text(json.dumps(info,indent=2))
        if g['status']!='linked':
            print(case,'abstain',flush=True)
            continue
        for arm in ARMS:
            body=variant(original,arm,g)
            data=json.dumps(body,allow_nan=False).encode()
            if arm=='original': check(sha(data)==header['request'],'changed baseline')
            stat=dict(case=case,arm=arm,request_sha=sha(data),prompt=body['messages'][0]['content'][0]['text'],
                      schema=body['response_format'],model=MODEL)
            prefix=args.out/(case+'_'+arm)
            if args.port:
                start=time.monotonic()
                reply=call(args.port,'/v1/chat/completions',data)
                stat.update(reply=reply,seconds=time.monotonic()-start)
                prefix.with_suffix('.raw.json').write_text(json.dumps(stat,indent=1))
                ans,verdict=parse(reply,body)
                stat.update(answer=ans,verdict=verdict)
            prefix.with_suffix('.json').write_text(json.dumps(stat,indent=1))
            print(case,arm,stat.get('answer',sha(data)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('pose','inputs','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--port',type=int)
    experiment(p.parse_args())
