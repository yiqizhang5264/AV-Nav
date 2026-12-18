"""One schema-constrained size-prior attempt for malformed inputs or replies.

Audit:   python -B scripts/ch4_batch_input_repair.py audit ROOT
Recover: python -B scripts/ch4_batch_input_repair.py repair SCAN PRIOR OUT --port N [--rescan NEW_SCAN]
The first two input directories remain immutable. A rejected detector box needs
a newly replayed prefix, never a clipped or fabricated crop.
"""
import argparse
import base64
import json
from pathlib import Path
import time

import ch4_batch_prior as prior
from ch4_batch_scan import usable_pixel_box
from ch4_final_three import call, sha, strict_json


MODEL = 'Qwen/Qwen3.5-9B'
PROPS = {k:dict(type='array', minItems=3, maxItems=3, items=dict(type='number'))
         for k in ('length_m','depth_m','height_m')}
PROPS.update(missing_toward=dict(type='string', enum=['LOW','HIGH','BOTH','NONE','UNKNOWN']),
             partial=dict(type='boolean'), size_confidence=dict(type='number', minimum=0, maximum=1),
             uncertainty=dict(type='string'))
SCHEMA = dict(type='object',properties=PROPS,required=list(PROPS),additionalProperties=False)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return strict_json(path.read_bytes())


def audit(root):
    """Check *all* recorded proposals, not just the cases rejected by the prior."""
    checked = {}
    rejected = []
    total = 0
    for path in sorted(root.glob('scan[01]/[0-9][0-9][0-9]/scan.json')):
        record = load(path)
        index = record['index']
        need(int(path.parent.name)==index and index not in checked, 'duplicate or incorrect scan index')
        checked[index] = record['uid']
        for event in record['events']:
            total += 1
            if not usable_pixel_box(event['box']):
                rejected.append(dict(index=index, uid=record['uid'], t=event['t'], box=event['box'],
                                     skipped=bool(event.get('skip')), at_fork=event['t']==record['fork']))
    need(set(checked)==set(range(92)) and len(set(checked.values()))==92, 'need 92 distinct scans')
    return dict(episodes=len(checked), boxes=total, invalid=rejected,
                rescan_uids=sorted({r['uid'] for r in rejected if not r['skipped']}))


def request(port, paths, text):
    """Preserve the original prompt, preprocessing, seed and decoding budget."""
    models=call(port,'/v1/models')['data']
    model, = [x for x in models if x['id']==MODEL]
    need([p.name for p in paths]==['history.png','current.png','annotation.png'], 'wrong view set')
    images={p.name:p.read_bytes() for p in paths}
    content=[dict(type='text',text=text)]
    for data in images.values():
        url='data:image/png;base64,'+base64.b64encode(data).decode('ascii')
        content.append(dict(type='image_url',image_url=dict(url=url)))
    fmt=dict(type='json_schema',json_schema=dict(name='size_prior',strict=True,schema=SCHEMA))
    params=dict(model=MODEL,temperature=0.,seed=0,max_tokens=950,
                messages=[dict(role='user',content=content)],
                chat_template_kwargs=dict(enable_thinking=False),response_format=fmt)
    body=json.dumps(params,allow_nan=False).encode()
    start=time.monotonic()
    raw=call(port,'/v1/chat/completions',body)
    elapsed=time.monotonic()-start
    need(raw['model']==MODEL and len(raw['choices'])==1,'model or completion count mismatch')
    return dict(model=model,raw=raw,elapsed_s=elapsed,request_sha256=sha(body),
                input_png_sha256={k:sha(v) for k,v in images.items()},prompt=text,response_format=fmt)


def checked_input(folder, scan):
    item=load(folder/'input.json')
    need(scan['status']=='trigger' and all(item[k]==scan[k] for k in
         ('uid','target','fork','dataset_hash','action_hash')), 'scan and fork mismatch')
    event=scan['events'][-1]
    need(item['box_xyxy']==event['box'] and item['score']==event['score'] and
         item['fork']==event['t'] and event['valid']>=24 and event['why'], 'invalid trigger evidence')
    need(item['mask_sha256']==sha((folder/'perception/mask.png').read_bytes()), 'mask mismatch')
    return item


def repair(scan_dir, previous, out, port, rescan=None):
    need(0<port<65536, 'invalid port')
    old=load(previous/'geometry.json')
    scan=load(scan_dir/'scan.json')
    orig=checked_input(scan_dir,scan)
    need(not (previous/'repair.json').exists(), 'cannot repeat a repair')
    need(previous.name==scan_dir.name, 'prior and original scan index differ')
    source=scan_dir
    old_request=None
    if old['status']=='input_failed':
        need(old['error']=='ValueError: invalid_pixel_box' and not usable_pixel_box(orig['box_xyxy']),
             'only a rejected pixel box can be replaced')
        need(rescan is not None, 'new scan required')
        source=rescan
        new=load(source/'scan.json')
        need(all(new[k]==scan[k] for k in ('uid','index','target','dataset_hash','action_hash',
             'baseline_actions','config')), 'rescan identity or configuration mismatch')
        need(new['min_box_px']==[2,2] and all(bool(e.get('skip'))!=usable_pixel_box(e['box'])
             for e in new['events']), 'inconsistent rescan filter')
        need(any(e['t']==orig['fork'] and e['box']==orig['box_xyxy'] and e.get('skip')
                 for e in new['events']), 'missing original rejected candidate')
        if new['status']=='no_trigger':
            need(new['fork'] is None, 'invalid empty rescan')
            out.mkdir(parents=True,exist_ok=False)
            prior.save(out/'repair.json',dict(uid=scan['uid'],status='no_trigger',submitted=0,
                       rescan=str(source),original=str(scan_dir),prior=str(previous)))
            return 'no_trigger'
        item=checked_input(source,new)
        need(usable_pixel_box(item['box_xyxy']) and item['fork']>=orig['fork'], 'invalid replacement')
    elif old['status']=='prior_failed':
        need(rescan is None and usable_pixel_box(orig['box_xyxy']), 'reuse original input for malformed reply')
        old_request=load(previous/'prior.json')
        choice=old_request['raw']['choices'][0]
        need(choice['finish_reason']=='stop','not a completed model reply')
        try:
            answer=strict_json(choice['message']['content'])
        except (TypeError,ValueError):
            answer=None
        # Do not reinterpret a physical disagreement or an unsuccessful observation as malformed JSON.
        need(not isinstance(answer,dict) or not set(PROPS).issubset(answer)
             or old['error'].startswith(('TypeError:', 'ValueError: invalid_truncation')),
             'not a missing field or malformed reply')
    else:
        raise ValueError('only input_failed or prior_failed cases are eligible')

    audit_record=dict(previous_status=old['status'],previous_error=old['error'],
                      original=str(scan_dir),prior=str(previous),source=str(source),
                      old_geometry_sha256=sha((previous/'geometry.json').read_bytes()),
                      input_sha256=sha((source/'input.json').read_bytes()),
                      uid=scan['uid'],original_fork=orig['fork'],fork=load(source/'input.json')['fork'],
                      submitted=0,port=port)

    def once(p,paths,text):
        need(not audit_record['submitted'],'only one request permitted')
        if old_request is not None:
            need(old_request['prompt']==text and old_request['input_png_sha256']==
                 {path.name:sha(path.read_bytes()) for path in paths}, 'prompt or image mismatch')
        audit_record['submitted']=1
        return request(p,paths,text)

    status=prior.process(source,out,port,request=once)
    prior.save(out/'repair.json',dict(audit_record,status=status))
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    subs.add_parser('audit').add_argument('root',type=Path)
    rep=subs.add_parser('repair')
    for arg in ('scan','prior','out'):
        rep.add_argument(arg,type=Path)
    rep.add_argument('--rescan',type=Path)
    rep.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    if args.command=='audit':
        print(json.dumps(audit(args.root),indent=2))
        return 0
    status=repair(args.scan,args.prior,args.out,args.port,args.rescan)
    print(status)
    return 0 if status in ('ok','no_trigger') else 1


if __name__=='__main__':
    raise SystemExit(main())
