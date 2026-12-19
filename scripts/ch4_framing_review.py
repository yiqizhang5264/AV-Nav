"""Submit only the final designated poses from a completed framing probe to local Qwen."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from ch4_final_three import call
import ch4_sector_review as review


def make(probe,model):
    events=[json.loads(r) for r in (probe/'active/events.jsonl').read_bytes().splitlines()]
    assert events[-1].get('reason')=='ready_for_joint_review' and events[-2]['event']=='review_request'
    req=events[-2]
    obj=req['plan']
    plan=review.Plan(**dict(obj,goals=tuple(review.Station(**s) for s in obj['goals'])))
    views=[]
    for v in req['views']:
        assert Path(v['name']).name==v['name']
        photo=(probe/'active'/(v['name']+'.png')).read_bytes()
        views.append(dict(v,png=photo))
    payload=review.request(plan,plan.key,views,model)
    return plan,req['views'],json.dumps(payload,allow_nan=False).encode()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('probe',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--port',type=int)
    args=p.parse_args()
    model='Qwen/Qwen3.5-9B'
    plan,views,data=make(args.probe,model)
    info=dict(views=views,request_sha256=hashlib.sha256(data).hexdigest(),model=model)
    if args.port is not None:
        if args.output.exists():raise FileExistsError(args.output)
        start=time.monotonic()
        reply=call(args.port,'/v1/chat/completions',data)
        info.update(reply=reply,seconds=time.monotonic()-start)
        with args.output.with_suffix('.raw.json').open('x') as f:json.dump(info,f,indent=2)
        info['parsed']=review.parse(reply,model,plan)
    with args.output.open('x') as f:json.dump(info,f,indent=2)
    print(info.get('parsed',info['request_sha256']))
