"""C: use pre-review instance support to defer ambiguous furniture decisions.
No labels, outcome, stop image, future pose or future depth are decision inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ch4_blind_review import canonical, match

# Old footprint checks in ch4_framing.estimate, now applied as an offline
# completeness proxy, not a calibrated probability of the object being present.
LIMITS = (.65,.35)
FURNITURE = frozenset(('bed','chair','couch','bench','ottoman'))
PRIOR_NAMES = ('low','mode','high')

def evidence(history,geom,prior,angles):
    x=np.asarray(history,dtype=float)
    assert x.ndim==2 and x.shape[1]==3 and len(x)>=24 and np.isfinite(x).all()
    axes=np.array([geom['tangent'],geom['front']],float)
    assert np.allclose(axes@axes.T,np.eye(2),atol=1e-4)
    # ch4_live_signal._merge uses 0.5 and 99.5 percentiles for the cumulative cloud.
    xy=x[:,:2]@axes.T
    spans=np.diff(np.quantile(xy,[.005,.995],axis=0),axis=0)[0]
    intervals=np.asarray(prior['intervals'],float)[:2]
    assert intervals.shape==(2,3) and (intervals>0).all() and np.isfinite(intervals).all()
    assert (np.diff(intervals,axis=1)>=0).all()
    def footprint(dims):
        ratio=spans/dims
        return dict(reference=dims.tolist(),fraction=ratio.clip(0.,1.).tolist(),
                    short=[bool(y) for y in ratio<LIMITS],complete=bool((ratio>=LIMITS).all()))
    out={k:footprint(intervals[:,i]) for i,k in enumerate(PRIOR_NAMES)}
    # Using current extent rather than the size prior may explain geometric changes.
    out['box']=footprint(np.asarray(geom['size'],float)[:2])
    out['spans_m']=spans.tolist()
    out['n_history']=len(x)
    out['prior_axis_reliable']=bool(prior['axis_reliable'])
    out['off_axis_deg']=[]
    for pos in angles:
        ray=np.asarray(pos[:2],float)-geom['center']
        u=abs(ray@axes[1])/np.linalg.norm(ray)
        out['off_axis_deg'].append(float(np.degrees(np.arccos(np.clip(u,0,1)))))
    return out

def decide(ans,target,g,ref='mode'):
    if not ans:return dict(b='untrusted',c='untrusted',reason='invalid')
    b=match(ans,target)
    primary=canonical(ans['category'])
    alternate=canonical(ans['alternative'])
    goal=canonical(target)
    # Evaluate only choices whose distinction depends on lateral support.
    # Competing category is recognition vs query on negatives; on positives,
    # require an actual rival identified by the model. No upgrade by priors.
    other=primary if b=='negative' else alternate
    related=bool(goal in FURNITURE and other in FURNITURE and goal!=other)
    c=b
    if b=='unknown': reason='already_unknown'
    elif not related: reason='no_competing_furniture'
    elif not (g['prior_axis_reliable'] or g['refitted']):
        reason='axis_unreliable'
        c='unknown'
    elif not g[ref]['complete']:
        reason='insufficient_span'
        c='unknown'
    else: reason='sufficient_span'
    return dict(b=b,c=c,reason=reason,confusable=related,primary=primary,alternative=alternate)

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def extract(root,r):
    # IDs only join to the active log. Only frames available before the original
    # semantic request are passed into evidence(). Post-review logs certify the
    # provenance of the two frozen arrays written at STOP.
    d=Path(r['path'])/'active'
    assert d.resolve().is_relative_to(root.resolve())
    log=d/'events.jsonl'
    a=[json.loads(s) for s in log.read_bytes().splitlines() if s.strip()]
    e=max(i for i,z in enumerate(a) if z['event']=='semantic_request')
    s=max(i for i,z in enumerate(a[:e]) if z['event']=='trigger')
    before=a[s:e]
    req=next(z for z in reversed(before) if z['event']=='review_request')
    assert req['plan']['uid']==r['uid'] and req['t']==a[e]['t'] and req['track']==a[s]['track']
    assert all(z['t']<=req['t'] for z in before)
    assert not any(z['event'] in ('update','trigger','review_request','semantic_request') for z in a[e+1:])
    stop=next(z for z in a[e+1:] if z['event']=='stop_approved')
    assert req['track']==stop['track'] and req['views'][0]['plan_key']==stop['plan_key']
    sd=next(z['info'] for z in reversed(a[:s]) if z['event']=='signal' and z['t']==a[s]['t'])
    source=Path(sd['folder'])/'geometry.json'
    initial=json.loads(source.read_bytes())
    assert np.allclose(initial['center'],a[s]['geometry']['center'])
    prior=initial['prior']
    assert prior['status']=='ok'
    fitted=[z for z in before if z['event']=='envelope' and z.get('geometry')]
    # stable_route restores the fitted envelope after a raw update.
    last=(fitted or [z for z in before if z.get('geometry')])[-1]
    g=last['geometry']
    assert not any(v['t']>req['t'] for v in req['views'])
    npz=d/'stop_inputs.npz'
    with np.load(npz,allow_pickle=False) as arrays:
        h=arrays['historical']
        shared=arrays['shared']
    assert (len(h),len(shared))==(a[e]['original_points'],a[e]['points'])
    assert len(shared)>=24
    result=evidence(h,g,prior,[v['pose'] for v in req['views']])
    result.update(refitted=bool(fitted),geometry_t=last['t'],geometry_source=last['event'],
                  axis_obs=sum(bool(z.get('accepted') and z.get('semantic') is not None) for z in before if z['event']=='axis_observation'),
                  n_shared=len(shared),uid=r['uid'],index=r['global_index'],review_t=req['t'],trigger_t=a[s]['t'],
                  view_t=[v['t'] for v in req['views']],request_sha=a[e]['request_sha'],
                  cloud_sha=hashlib.sha256(h.tobytes()).hexdigest(),log=str(log),log_sha=sha(log),
                  src=str(source),src_sha=sha(source),cloud=str(npz),track=req['track'],
                  tangent=g['tangent'],front=g['front'],center=g['center'])
    return result

if __name__=='__main__':
    from ch4_prompt_replay import cohort, ROOT
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    opt=ap.parse_args()
    full=[extract(ROOT,r) for r in cohort()[0]]
    assert len(full)==39 and len(set(x['uid'] for x in full))==39
    with (opt.folder/'support.jsonl').open('x') as fp:
        for record in full:fp.write(json.dumps(record,allow_nan=False)+'\n')
    print('N',len(full),'refit',sum(q['refitted'] for q in full),'axes',sum(bool(q['axis_obs']) for q in full))
