"""Frozen-input mechanism checks. No simulator labels, new policy actions or injected STOP.

Run the old and new controllers on identical archived inputs. In particular a
later photo set is a separate test once a second activation has been blocked.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import subprocess
import sys
import numpy as np
import ch4_evidence as change
from ch4_assoc_env import load, save, sha, digest, check
import ch4_sector_live as live
import ch4_sector_review as review
import ch4_assoc_policy as base
import ch4_live_signal as signal
from ch4_assoc_run import reviewer


def geometry(g):
    return {k:np.asarray(v) if k in ('center','tangent','front') else v for k,v in g.items()}


def read_view(p):
    with np.load(p,allow_pickle=False) as raw:
        return {k:raw[k] for k in raw.files}


class Camera:
    def __init__(self,path):
        data=read_view(path)
        self.frame=data['pose'],data['axes'],data['depth']
        self.f=float(data['f'])
        self.rgb=data['rgb']
        self.boxes=[dict(box=b.tolist(),mask=m,score=float(s)) for b,m,s in
                    zip(data['boxes'],data['raw_masks'],data['scores'])]

    def measure(self,i):
        return change.observation(self.frame,self.boxes[i],self.f)


def history(run,frames,events,out):
    """Reproduce initial proposals and all subsequent historical point updates."""
    observed={x['t']:x for x in events if x['event']=='obs'}
    activations=[e for e in events if e['event']=='trigger']
    row={}
    for start in activations:
        t=start['t']
        first=next(e['info'] for e in events if e['event']=='signal' and e['t']==t)
        cand=first['candidates'][first['index']]
        check(not cand['associated_boxes'],'need prior associated samples for initial reconstruction')
        g=geometry(load(run/'active/signal'/Path(first['folder']).name/'geometry.json'))
        v=frames(t)
        mask=v.measure(first['index'])['mask']
        points=signal._reduced(signal._bounded(g,signal._points(v.frame,mask)))
        check(len(points)==start['points'],'initial instance mismatch')
        stop=next(x['t'] for x in events if x['t']>=t and x['event']=='return_to_native')
        span=[e for e in events if t<e['t']<=stop]
        updates={e['t']:e for e in span if e['event']=='update'}
        fitted={e['t']:e['geometry'] for e in span if e['event']=='envelope' and e['geometry']}
        stable=None
        checks=[]
        for i in range(t+1,stop+1):
            if not observed[i]['boxes']:
                continue
            now=frames(i)
            candidate,cloud,info=signal.update(g,points,now.frame,now.rgb,now.boxes)
            check(info['matched']==(i in updates),'acceptance differs t'+str(i))
            if not info['matched']:
                continue
            record=updates[i]['info']
            check(record['points']==len(cloud) and record['index']==info['index'] and
                  abs(info['recall']-record['recall'])<1e-7,'different update t'+str(i))
            checks.append(i)
            points=cloud
            if i in fitted:
                stable=dict(candidate,**geometry(fitted[i]))
            g=stable if stable is not None else candidate
        row[t]=dict(g=g,points=points,stop=stop,start=start,
                    rounds=max(e['rid'] for e in [start,*span] if e['event'] in ('trigger','round')))
        save(out/f'history_{t}.json',dict(t=t,stop=stop,updates=checks,count=len(points),geometry=live.compact(g)))
    return row


def continuity(events,frames,runs):
    t,u=sorted(runs)[:2]
    old=runs[t]
    release=old['stop']
    tip=frames(release)
    logs=[]
    ctx=SimpleNamespace(shelved={},track=old['start']['track'],g=old['g'],points=old['points'],
                 round=old['rounds'],lineage=set(map(tuple,old['start']['lineage'])),
                 t=release,xy=tip.frame[0][:2],phase='trip',frames=[tip.frame],f=tip.f,
                 boxes=tip.boxes,log=lambda tag,**kw:logs.append(dict(event=tag,**kw)))
    change.Controller.archive(ctx)
    def check_one(i):
        view=frames(i)
        info=next(v['info'] for v in events if v['t']==i and v['event']=='signal')
        cand=info['candidates'][info['index']]
        ctx.frames=[view.frame]
        ctx.t=i
        ctx.xy=view.frame[0][:2]
        ctx.boxes=view.boxes
        p,r=live.continue_track(ctx.shelved,cand,ctx.xy,i)
        a,b=change.Controller.prior_budget(ctx,cand)
        return dict(t=i,old=[getattr(p,'track',None),r],new=[getattr(a,'track',None),b])
    checks=[check_one(i['t']) for i in events if i['event']=='signal' and i['t']>=u and
            i['info']['status'] in ('turn_only','review')]
    return dict(release=release,checks=checks,log=logs)


def make_plan(doc):
    return review.Plan(**dict(doc,goals=tuple(review.Station(**d) for d in doc['goals'])))


def bundle(events,arm,frames):
    last=arm['stop']
    # An exposure can cause a new round at the same t. Only events AFTER
    # that transition belong to the last round.
    epoch=max(j for j,v in enumerate(events) if v['event']=='round' and v['t']<=last)
    ev=[x for x in events[epoch:] if x['t']<=last]
    snapshots=[]
    for v in ev:
        if v['event']=='station_failure':
            failed=v['station']
        if v['event']=='proposal' and v['plan']:
            proposal=make_plan(v['plan'])
            if v['repair']:
                goals=list(plan.goals)
                ix='ABC'.index(failed)
                goals[ix]=proposal.goals[ix]
                plan=replace(plan,goals=tuple(goals))
            else:
                plan=proposal
        if v['event']=='station_order':
            check(v['plan_key']==plan.key, 'plan hash')
        if v['event']=='exposure' and v['check']['valid'] and v['projected']:
            snapshots.append(v)
    check(len(snapshots)==len(plan.groups),'partial round')
    return plan,snapshots


def evaluate(events,arm,frames,args,kind):
    class Probe(base.Controller if kind=='original' else change.Controller):
        def __init__(self):
            self.mode=load(args.run/'birth.json')['parameters']['CH4_FRAMING']
            self.captures={}
            self.exposures=[]
            self.account=[]
            self.fault=None
            self.reason=None
            self.authorized=False
            self.sender=self.submit
            self.t=arm['stop']
            self.model='Qwen/Qwen3.5-9B'
            self.points=arm['points']
            self.g=arm['g']
            self.frames=[]
            self.plan_doc,self.shots=bundle(events,arm,frames)
            self.track=self.plan_doc.track_id
            self.round=self.plan_doc.round_id

        def log(self,event,**kw):
            self.account.append(json.loads(json.dumps(dict(event=event,**kw),default=live.conv)))

        def submit(self,raw):
            self.request=raw
            if not args.infer:
                raise NoInference
            return reviewer(SimpleNamespace(assoc=args.assoc,out=args.out,cache=None),raw)

        def finish(self,reason):
            self.reason=reason

        def dock(self):
            self.reason='positive_at_gate_no_motion'

    class NoInference(Exception):
        pass

    c=Probe()
    for v in c.shots:
        n=v['t']
        a=frames(n)
        check(len(a.boxes)==1,'require separate surfaces')
        c.t=n
        c.frames=[a.frame]
        c.f=a.f
        c.boxes=a.boxes
        c.rgb=a.rgb
        check(sha(a.rgb.tobytes())==sha(np.array(live.Image.open(args.run/'active'/(v['name']+'.png'))).tobytes()),
              'image changed')
        check1=c.check_framing(v['check'],v['projected'])
        if not check1['valid']:
            return dict(status='arrival_rejected',t=n,check=check1)
        png=live.shot_data(a.rgb)
        c.exposures.append(dict(uid=c.plan_doc.uid,track_id=c.track,round_id=c.round,plan_key=c.plan_doc.key,
                station=v['slot'],t=n,name=v['name'],valid=True,revalidated=False,designated=True,
                pose=[*v['actual'],v['projected']['yaw'],v['projected']['pitch']],bbox=v['projected']['bbox'],
                png=png,rgb_sha256=sha(a.rgb.tobytes())))
    check(c.t==arm['stop'],'last frame')
    try:
        c.verify()
    except NoInference:
        c.reason='ready_for_semantics'
    result=dict(status=c.reason,log=c.account,accepted=c.authorized)
    if hasattr(c,'request'):
        result['request_sha']=sha(c.request)
    return result


def controls(args,events,frames,runs):
    a,b=sorted(runs)[:2]
    trials={}
    other=next(x['t'] for x in events if x['event']=='exposure' and x['check']['valid']
               and len(frames(x['t']).boxes)==1)
    # Use each actually failed exposure, with its original envelope and original checks.
    for v in events:
        if v['event']=='exposure' and not v['check']['valid']:
            f=frames(v['t'])
            m=f.measure(0)
            trials['edge_'+str(v['t'])]=dict(original=v['check'],edge=change.edge(m['mask']),
                    measured_gate=change.surface_check(runs[a]['g'],runs[a]['points'],
                              {'X':m,'Y':frames(other).measure(0)})[0])
    final=runs[b]
    plan,shots=bundle(events,final,frames)
    views={k:frames(x['t']).measure(0) for k,x in zip('ABC',shots)}
    trials['spatial_without_framing']=base.gate(views)[0]
    # Same RGB, transfer only the alternative mask (the nearby bed, picked before this run).
    alt={}
    for k in ['A','B','C','A_alt']:
        with np.load(args.assoc/'cap09'/(k+'.npz'),allow_pickle=False) as item:
            alt[k]={name:item[name] for name in ('pose','axes','depth','f','raw_mask','mask')}
    ga=next(e['geometry'] for e in reversed(list(map(json.loads,open(args.dock/'active/events.jsonl'))))
            if e['event']=='envelope' and e['geometry'])
    with np.load(args.dock/'stop_inputs.npz',allow_pickle=False) as cur:
        historical=cur['historical']
    for k in ['A','A_alt']:
        v=dict(A=alt[k],B=alt['B'],C=alt['C'])
        why,report=change.surface_check(geometry(ga),historical,v)
        status=base.gate(v)[0]['status']
        trials['control_'+k]=dict(why=why,proof=report,association=status,
                                      eligible=why is None and status=='linked')
    return trials


def run(args):
    evidence=load(args.frames/'rebuild.json')
    check(evidence['input_sha']==digest(args.run/'active/events.jsonl') and
          not evidence['mask_differences'],'invalid reconstruction')
    table={i['t']:i['sha256'] for i in evidence['frames']}
    def frames(i):
        path=args.frames/f't{i}.npz'
        check(digest(path)==table[i],'tampered frame')
        return Camera(path)
    args.out.mkdir(exist_ok=False)
    events=list(map(json.loads,open(args.run/'active/events.jsonl')))
    save(args.out/'setup.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        command=sys.argv,frames=digest(args.frames/'rebuild.json'),origin=evidence['source_commit']))
    runs=history(args.run,frames,events,args.out)
    continuity_test=continuity(events,frames,runs)
    save(args.out/'budget.json',continuity_test)
    print(continuity_test['checks'],flush=True)
    arm=runs[sorted(runs)[1]]
    for k in ['original','new']:
        result=evaluate(events,arm,frames,args,k)
        print(k,result['status'],flush=True)
        save(args.out/(k+'.json'),result)
    results=controls(args,events,frames,runs)
    save(args.out/'controls.json',results)
    print('controls',[(k,v.get('eligible',v.get('status',v.get('measured_gate')))) for k,v in results.items()])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for field in ('run','frames','assoc','dock','out'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--infer',action='store_true',help='Run real local semantic review on eligible new requests')
    run(parser.parse_args())
