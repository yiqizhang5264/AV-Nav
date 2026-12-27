"""Rebuild a live request independently of saved prompts or model decisions."""
import hashlib
import json
import ch4_name_live as name
import ch4_assoc_review as semantic
import ch4_sector_review as sector
from ch4_live92_metrics import check


def digest(body):
    return hashlib.sha256(json.dumps(body,allow_nan=False).encode()).hexdigest()


def payload(run, uid, target, r, association):
    # HM3D task label -> detector vocabulary, as in ch4_batch_scan.NAMES.
    target = {'sofa':'couch','tv_monitor':'tv','plant':'potted plant'}.get(target,target)
    p = dict(r['plan'])
    p['goals'] = tuple(sector.Station(**v) for v in p['goals'])
    plan = sector.Plan(**p)
    photos = [dict(v,png=(run/'active'/(v['name']+'.png')).read_bytes()) for v in r['views']]
    check(plan.uid==uid and plan.target==target and plan.track_id==r['track']
          and 1<=len(photos)<=3 and all(v['plan_key']==plan.key for v in photos), 'wrong identity')
    g = association['evidence']
    check(g['status']=='linked' and (len(photos)>1 or g.get('mode')=='single_history'), 'unassociated')
    body = sector.request(plan, plan.key, photos, semantic.MODEL, prefix_order=r.get('prefix_order'))
    old = (semantic.single_request(body, target) if len(photos)==1
           else semantic.variant(body, 'linked_semantics', g))
    packet = name.prepare(old, target, len(photos))
    return digest(old), packet, [hashlib.sha256(v['png']).hexdigest() for v in photos]


def validate(run, uid, target, r, association, q, answer, review):
    _, body, _ = payload(run, uid, target, r, association)
    check(digest(body)==q['request_sha'] and q['instructions']==body['messages'][0]['content'][0]['text']
          and q['points']>=24, 'changed prompt or geometry')
    try:
        ans, state = name.judge(answer['answer'], body, r['plan']['target'])
    except (KeyError, ValueError, TypeError):
        check(not review, 'invalid response used')
        return False
    check(review and review['result']==ans and review['verdict']==state, 'name gate mismatch')
    return state=='positive'
