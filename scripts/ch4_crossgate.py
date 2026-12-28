"""Cross the two active review rules on the identical archived inputs of regressed trajectories.
Never runs Habitat or uses a simulator label in the model input.
"""
import argparse
import json
from pathlib import Path
import ch4_prompt_replay as replay
import ch4_name_live as name
from ch4_prompt_replay import read,serialize,sector,semantic,policy,sha,check

def judge(response,packet,target):
    if packet['response_format']['json_schema']['name']=='object_name':
        return name.judge(response,packet,target)
    return policy.verdict(response,packet)


def jobs(root):
    ref = read(root/'paired_reference.json')
    final = read(root/'final.json')
    check(final['complete'],'not complete')
    items = []
    for old in ref:
        uid = old['uid']
        new = final['results'][uid]
        if old['success']!=1 or new['success']!=0:
            continue
        for label,record in [('old',old),('new',new)]:
            d=Path(record['path'])
            launch=read(d.parent/'launch.json')
            chat=Path(launch['chat'])
            check(read(d/'birth.json')['control']=='live_from_reset' and
                  launch['uid']==uid and launch['commit']==record['policy_commit'],'wrong run')
            ev=list(map(json.loads,(d/'active/events.jsonl').read_bytes().splitlines()))
            n=0
            for e in ev:
                k=e['event']
                if k=='review_request':req=e
                elif k=='association':assoc=e
                elif k=='semantic_request':sent=e
                elif k=='semantic_response':ans=e
                elif k!='review':continue
                else:
                    n+=1
                    check(all(x['t']==e['t'] for x in (req,assoc,sent,ans)),'unpaired')
                    p=dict(req['plan'])
                    p['goals']=tuple(sector.Station(**v) for v in p['goals'])
                    plan=sector.Plan(**p)
                    g=assoc['evidence']
                    views=[dict(v,png=(d/'active'/(v['name']+'.png')).read_bytes()) for v in req['views']]
                    check(g['status']=='linked' and plan.uid==uid and all(
                          v['plan_key']==plan.key and v['valid'] and v['designated'] and
                          v['revalidated'] and v['track_id']==req['track'] for v in views),'unlinked')
                    body=sector.request(plan,plan.key,views,semantic.MODEL,prefix_order=req.get('prefix_order'))
                    original=(semantic.single_request(body,plan.target) if len(views)==1
                              else semantic.variant(body,'linked_semantics',g))
                    revised=name.prepare(original,plan.target,len(views))
                    check(original['messages'][0]['content'][1:]==revised['messages'][0]['content'][1:],'image/pose change')
                    actual = original if label=='old' else revised
                    seq=int(ans['answer']['id'].split('-')[-1])
                    receipt=read(chat/('call_%03d.json'%seq))
                    images=[sha(v['png']) for v in views]
                    check(sha(serialize(actual))==sent['request_sha']==receipt['request_sha'] and
                          receipt['images']==images and receipt['reply']==ans['answer'] and
                          judge(ans['answer'],actual,plan.target)==(e['result'],e['verdict']),'bad receipt')
                    for arm,packet in [('old',original),('new',revised)]:
                        raw=serialize(packet)
                        row=dict(index=len(items)+1,uid=uid,views=len(views),target=plan.target,
                                 t=e['t'],arm=arm,source=label,observed=e['verdict'],path=str(d),
                                 success=record['success'],images=images,request_sha=sha(raw),
                                 observed_sha=sent['request_sha'],receipt=seq,
                                 prompt=packet['messages'][0]['content'][0]['text'])
                        items.append((row,raw,read(chat/'plan.json')))
            check(n==record['reviews'],'invalid call count')
            print(uid,label,n,flush=True)
    return items


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--check',action='store_true')
    opt=parser.parse_args()
    batch=jobs(opt.source)
    print('verified jobs',len(batch),flush=True)
    if not opt.check:
        replay.run_jobs(opt.out.resolve(),0,batch,sha((opt.source/'final.json').read_bytes()),judge)
