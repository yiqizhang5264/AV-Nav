"""Isolated input adapter for variable-size, same-round review. No control or model calls.

The geometry provider must validate floor and room membership, support, visibility,
path and the real arrival pose. Do not use old partial triplets as shorter plans.
"""
from dataclasses import dataclass
from itertools import combinations, product
import base64
import io
import json
import math
from PIL import Image
from ch4_final_three import check, sha, strict_json, vector

LABELS = ('chair', 'couch', 'bed', 'potted plant', 'toilet', 'tv')
PARTS = (('ABC',), ('AB','C'), ('AC','B'), ('A','BC'), ('A','B','C'))


@dataclass(frozen=True)
class Station:
    xy: tuple
    theta: float  # degrees, in the unwrapped angular frame used by the geometry provider
    radius: float
    margin: float  # minimum normalized image edge clearance
    eligible: bool  # all checks positive, False for unknown


@dataclass(frozen=True)
class Plan:
    uid: str
    track_id: str
    target: str
    round_id: int
    t0: int
    refs: tuple
    goals: tuple
    groups: tuple
    representatives: tuple

    @property
    def key(self):
        import dataclasses
        blob = json.dumps(dataclasses.asdict(self),sort_keys=True,allow_nan=False)
        return sha(blob.encode())


def reference_angles(arcs):
    """Disjoint angle intervals in degrees. Unwrap around a gap before entry."""
    check(len(arcs)>0, 'no certified sector')
    last = -math.inf
    for a,b in arcs:
        check(math.isfinite(a) and math.isfinite(b) and last < a <= b, 'invalid union')
        last = b
    check(arcs[-1][1]-arcs[0][0]<=360, 'angles must occupy at most one revolution')
    v = sum(b-a for a,b in arcs)/2
    for a,b in arcs:
        if v<=b-a+1e-10:
            return arcs[0][0],min(b,a+v),arcs[-1][1]
        v -= b-a
    raise ValueError('bad angle union')


def make_plan(uid,track_id,target,round_id,t0,arcs,range_at,candidates,*,ideal_refs=None,station_rank=None):
    """Freeze K before acquisition. Three angular slots can share a planned station."""
    check(uid and track_id and target in LABELS and round_id in (1,2,3) and t0>=0,'identity')
    refs = reference_angles(arcs) if ideal_refs is None else tuple(ideal_refs)
    check(len(refs)==3 and all(map(math.isfinite,refs)), 'invalid sector references')
    pool = []
    for q in candidates:
        if q.eligible is not True:
            continue
        check(len(q.xy)==2 and all(map(math.isfinite,(*q.xy,q.theta,q.radius,q.margin)))
              and q.radius>0 and q.margin>=0, 'invalid candidate')
        if any(lo<=q.theta<=hi for lo,hi in arcs):
            pool.append(q)
    check(pool,'no certified poses')
    buckets = [[],[],[]]
    def delta(a,b):
        return abs((a-b+180)%360-180)
    for q in pool:
        buckets[min(range(3),key=lambda j:delta(q.theta,refs[j]))].append(q)
    selected = {}
    for slot,a,group in zip('ABC',refs,buckets):
        r = range_at(a)
        check(r is not None and math.isfinite(r) and r>0,'no ideal radius')
        def rank(q):
            if station_rank is not None:
                return station_rank(q,a,r),-q.margin,q.xy
            return math.hypot(q.radius-r,r*math.radians(delta(q.theta,a))),-q.margin,q.xy
        selected[slot] = min(group or pool,key=rank)
    def dist(a,b):
        return math.dist(selected[a].xy,selected[b].xy)
    choices = []
    for parts in PARTS:
        if any(dist(a,b)>=.25-1e-10 for group in parts for a,b in combinations(group,2)):
            continue
        if station_rank is not None:
            # The cheapest member of AB may be closer than a step to C.
            # Enumerate the at most three choices instead of chaining merges.
            for reps in product(*parts):
                separation=min((dist(a,b) for a,b in combinations(reps,2)),default=1.)
                if separation<.25-1e-10:continue
                cost=sum(station_rank(selected[s],refs['ABC'.index(k)],range_at(refs['ABC'.index(k)]))
                         for s,group in zip(reps,parts) for k in group)
                choices.append((len(parts),cost,-sum(selected[k].margin for k in reps),parts,reps))
            continue
        reps = tuple(max(group,key=lambda s:(selected[s].margin,-sum(dist(s,t) for t in group),-ord(s)))
                     for group in parts)
        separation = min((dist(a,b) for a,b in combinations(reps,2)),default=0)
        choices.append((len(parts),-separation,-sum(selected[k].margin for k in reps),parts,reps))
    _,_,_,groups,reps = min(choices)
    return Plan(uid,track_id,target,round_id,t0,refs,tuple(selected.values()),groups,reps)


def schema(k):
    check(k in (1,2,3),'invalid view count')
    props = {'view_'+str(n+1):dict(type='string') for n in range(k)}
    props.update(diagnostic_features=dict(type='string'), alternative=dict(type='string'),
                 limitations=dict(type='string'),
                 association=dict(type='string',enum=['single'] if k==1 else ['same','different','uncertain']),
                 verdict=dict(type='string',enum=['positive','negative','unknown']))
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)


def request(plan,final_plan_key,views,model,*,prefix_order=None):
    """Call with the active ledger key after final geometry revalidation. RGB bytes stay in memory."""
    check(plan.key==final_plan_key,'superseded plan')
    k = len(plan.groups)
    if prefix_order is None:
        check(len(views)==k and set(v['station'] for v in views)==set(plan.representatives),
              'missing or undesignated station')
    else:
        # Preserve the original plan and key. Only a contiguous, in-order set
        # starting at the first station is eligible while the trip is active.
        check(len(prefix_order)==k and set(prefix_order)==set(plan.representatives)
              and 0<len(views)<k and [v['station'] for v in views]==list(prefix_order[:len(views)]),
              'invalid review prefix')
        k=len(views)
    single = ('This is a single-view review. Report association as single. Do not infer consistency '
              'across views. If the object lacks identifying features, return unknown.')
    multi = ('Check the same physical instance across views using geometry, landmarks, and material. '
             'Use complementary details, never majority voting. If association is uncertain or '
             'different, return unknown.')
    prompt = (f'Inspect the object indicated by the approximate box for category {plan.target} '
              f'in exactly {k} designated RGB image(s). '+(single if k==1 else multi)+
              ' Describe visible evidence or limitations for each image and the strongest alternative. '
              'Choose positive only with clear category evidence, negative only for a clear other '
              'category, otherwise unknown. Do not infer navigation success. Poses are forward, '
              'left in metres and yaw, pitch in degrees. Boxes use pixel left, top, right, bottom.')
    parts = [dict(type='text',text=prompt)]
    hashes = []
    last = plan.t0-1
    for i,v in enumerate(views,1):
        check(v['plan_key']==final_plan_key and v['round_id']==plan.round_id and
              v['track_id']==plan.track_id and v['uid']==plan.uid,'mixed plan, rounds or tracks')
        check(v['valid'] is True and v['revalidated'] is True and v['designated'] is True,
              'real pose, frame and final association checks required')
        check(type(v['t']) is int and v['t']>last,'invalid exposure order')
        last = v['t']
        check(vector(v['pose']) and vector(v['bbox']),'bad geometry')
        l,t,r,b = v['bbox']
        check(0<=l<r<=640 and 0<=t<b<=480,'invalid crop')
        check(all(math.dist(v['pose'][:2],w['pose'][:2])>=.25-1e-10 for w in views[:i-1]),
              'actual camera positions collapsed, replan without shortening the manifest')
        check(math.dist(v['pose'][:2],plan.goals['ABC'.index(v['station'])].xy)<.25-1e-10,
              'outside actual arrival tolerance')
        png = v['png']
        with Image.open(io.BytesIO(png)) as im:
            check((im.format,im.mode,im.size,im.n_frames)==('PNG','RGB',(640,480),1),'native RGB required')
            rgb = sha(im.tobytes())
        check(rgb==v['rgb_sha256'] and rgb not in hashes,'wrong or duplicate RGB')
        hashes.append(rgb)
        meta = dict(view=i,pose=v['pose'],bbox=v['bbox'])
        parts.append(dict(type='text',text=json.dumps(meta,allow_nan=False)))
        parts.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+
                                                          base64.b64encode(png).decode('ascii'))))
    return dict(model=model,messages=[dict(role='user',content=parts)],temperature=0,seed=0,n=1,
                stream=False,max_tokens=1024,chat_template_kwargs={'enable_thinking':False},
                response_format=dict(type='json_schema',json_schema=dict(name='review_'+str(k),
                                                                         strict=True,schema=schema(k))))


def parse(reply,model,plan):
    check(reply['model']==model and len(reply['choices'])==1,'model or count mismatch')
    choice=reply['choices'][0]
    check(choice['finish_reason']=='stop','incomplete completion')
    obj=strict_json(choice['message']['content'])
    fields=schema(len(plan.groups))['properties']
    check(isinstance(obj,dict) and set(obj)==set(fields),'wrong answer fields')
    for k,prop in fields.items():
        check(isinstance(obj[k],str) and obj[k].strip() and
              ('enum' not in prop or obj[k] in prop['enum']),'bad '+k)
    if obj['association'] in ('different','uncertain'):
        obj['verdict']='unknown'
    return obj
