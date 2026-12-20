"""Forced single-station interface diagnostic on real frozen RGB-D.

Every exposure of the selected activation is tested in its own synthetic K=1
plan. No online strategy can shorten its original plan this way. Never report
these calls as natural K=1 triggers, newly reached sites or recovered episodes.
"""
from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path
from urllib.parse import urlparse
import numpy as np

import ch4_evidence as active
import ch4_sector_live as live
import ch4_sector_review as review
import ch4_guard_check as rebuild
from ch4_assoc_env import check,load,save,sha,digest
from ch4_assoc_review import MODEL


class Diagnostic(active.Controller):
    def log(self,event,**kwargs):
        self.records.append(json.loads(json.dumps(dict(event=event,**kwargs),default=live.conv)))

    def finish(self,reason):
        self.reason=reason

    def dock(self):
        check(self.authorized,'no clearance')
        self.reason='positive_dock_not_executed'

    def proposal(self,repair):
        check(not repair,'a new synthetic test has one station')
        return self.test_plan,np.ones((live.route.N,live.route.N),bool),{}

    def submit(self,raw):
        body=json.loads(raw)
        parts=body['messages'][0]['content']
        check(len(parts)==3 and parts[-1]['type']=='image_url','unexpected images')
        self.request_sha=sha(raw)
        if self.service is None:
            raise NoService
        r=load(self.service/'ready.json')['env']
        port=urlparse(r['OPENAI_BASE_URL']).port
        response=live.call(port,'/v1/chat/completions',raw,timeout=600)
        found=[a for f in self.service.glob('call_*.json') if (a:=load(f))['request_sha']==self.request_sha]
        check(len(found)==1 and found[0]['images']==[self.photo_sha] and
              found[0]['kind']=='active_single' and found[0]['reply']==response,'service receipt')
        return response


class NoService(Exception):
    pass


def test_shot(args,events,frames,trigger,shot):
    t=shot['t']
    part=args.out/f't{t}'
    part.mkdir()
    prior=frames(trigger['t'])
    cam=frames(t)
    png=(args.run/'active'/(shot['name']+'.png')).read_bytes()
    check(live.shot_data(cam.rgb)==png,'RGB differs')
    section=[e for e in events if trigger['t']<=e['t']<=t]
    plan=next(e['plan'] for e in reversed(section) if e['event']=='proposal' and e['plan'])
    result=dict(t=t,original_k=len(plan['groups']),slot=shot['slot'],png_sha=sha(png),
                detector_scores=[b['score'] for b in cam.boxes],diagnostic=True)
    # Clip the frozen history at this timestamp. This marker ends the reader only.
    snapshot=rebuild.history(args.run,frames,section+[dict(event='return_to_native',t=t)],part)[trigger['t']]
    c=Diagnostic.__new__(Diagnostic)
    c.mode=load(args.run/'birth.json')['parameters']['CH4_FRAMING']
    c.records=[]
    c.floor=object()
    c.track=trigger['track']
    c.uid,c.target,c.round=plan['uid'],plan['target'],plan['round_id']
    c.begin=c.t=trigger['t']
    c.lineage=set(map(tuple,trigger['lineage']))
    c.frames,c.boxes,c.f=[prior.frame],prior.boxes,prior.f
    c.trigger_geometry=active.trigger_view(c)
    c.t,c.xy,c.rgb,c.boxes=t,np.asarray(shot['actual']),cam.rgb,cam.boxes
    c.frames.append(cam.frame)
    c.g,c.points=snapshot['g'],snapshot['points']
    c.model,c.service,c.sender=MODEL,args.service,c.submit
    c.photo_sha=sha(png)
    c.phase,c.fault,c.captures='plan',None,{}
    c.reason,c.authorized,c.accepted,c.request_sha=None,False,None,None
    # Restrict the candidate pool to one recorded landing. Real path feasibility
    # comes from the source run, not this stand-in planner grid.
    s=review.Station(tuple(c.xy),0.,float(np.linalg.norm(c.xy-c.g['center'])),.0,True)
    c.test_plan=review.make_plan(c.uid,c.track,c.target,c.round,plan['t0'],[(-1.,1.)],lambda _:s.radius,[s])
    check(c.plan() and len(c.plan_doc.groups)==1,'wrong station count')
    proj=shot['projected']
    check_data=c.check_framing(shot['check'],proj)
    if not proj or not check_data['valid']:
        c.reason='arrival_rejected'
    else:
        c.exposures=[dict(uid=c.uid,track_id=c.track,round_id=c.round,plan_key=c.plan_doc.key,
            station=c.plan_doc.representatives[0],t=t,name=shot['name'],valid=True,revalidated=False,
            designated=True,pose=[*shot['actual'],proj['yaw'],proj['pitch']],bbox=proj['bbox'],
            png=png,rgb_sha256=sha(cam.rgb.tobytes()))]
        try:
            c.verify()
        except NoService:
            c.reason='ready_no_inference'
    result.update(reason=c.reason,request_sha=c.request_sha,events=c.records)
    save(part/'probe.json',result)
    print(t,result['original_k'],result['detector_scores'],c.reason,flush=True)
    return {k:v for k,v in result.items() if k!='events'}


def run(args):
    args.out.mkdir(exist_ok=False)
    path=args.run/'active/events.jsonl'
    doc=load(args.frames/'rebuild.json')
    check(digest(path)==doc['input_sha'] and not doc['mask_differences'],'reconstruction mismatch')
    hashes={x['t']:x['sha256'] for x in doc['frames']}
    @lru_cache(maxsize=32)
    def frames(t):
        fp=args.frames/f't{t}.npz'
        check(digest(fp)==hashes[t],'frozen hash')
        return rebuild.Camera(fp)
    events=list(map(json.loads,path.read_bytes().splitlines()))
    triggers=[e for e in events if e['event']=='trigger']
    check(1<=args.activation<=len(triggers),'no such historical activation')
    trigger=triggers[args.activation-1]
    end=next(e['t'] for e in events if e['t']>=trigger['t'] and e['event']=='return_to_native')
    shots=[e for e in events if e['event']=='exposure' and trigger['t']<=e['t']<=end]
    check(shots,'no source photos')
    result=[test_shot(args,events,frames,trigger,s) for s in shots]
    save(args.out/'summary.json',dict(diagnostic=True,activation=args.activation,
         script=digest(__file__),controller=digest(active.__file__),source=digest(path),
         trigger=trigger['t'],samples=result,service=str(args.service) if args.service else None))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for key in ('run','frames','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--service',type=Path)
    cli.add_argument('--activation',type=int,default=1)
    run(cli.parse_args())
