"""Frozen station-repair replay. Stops before the first new PointNav inference.

Use a validated ch4_guard_rebuild --all archive. Reconstruct the instance using
only its logged causal sources and the camera poses available at each proposal.
No semantic labels, occupancy truth, evaluator distances or model queries.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np

import ch4_evidence as active
import ch4_live_signal as signal
import ch4_sector_live as live
from ch4_guard_check import Camera,make_plan,geometry
from ch4_assoc_env import check,digest,load,save


class RouteFound(Exception):
    """The live path planner has requested its first low-level action."""


def intercept(*args,**kwargs):
    raise RouteFound


class Probe(active.Controller):
    def log(self,event,**kw):
        self.logbook.append(json.loads(json.dumps(dict(t=self.t,event=event,**kw),default=live.conv)))

    def archive(self):
        pass

    def step_at(self,t):
        state=self.obs[t]
        x=self.cameras[t]
        self.xy=np.array(state['xy'])
        self.yaw=state['yaw']
        self.pitch=state['pitch']
        self.t=t
        self.frames=[s.frame for s in self.cameras[:t+1]]
        self.f,self.rgb,self.boxes=x.f,x.rgb,x.boxes

    def run_to_route(self):
        try:
            return self.advance()
        except RouteFound:
            return 'pointnav_requested'


def reconstruct(run,events,c,trigger,end):
    t=trigger['t']
    info=next(e['info'] for e in events if e['t']==t and e['event']=='signal')
    idx=info['index']
    folder=run/'active/signal'/Path(info['folder']).name
    prior=geometry(load(folder/'geometry.json')['prior'])
    prior['size']=np.asarray(prior['size'])
    cam=c.cameras[t]
    g=signal._geometry(load(folder/'measurement.json'),prior,cam.frame)
    g,_=signal._history_span(g,[v.frame for v in c.cameras[:t+1]])
    mask=cam.measure(idx)['mask']
    p=signal._reduced(signal._bounded(g,signal._points(cam.frame,mask)))
    for old_t,old_index in info['candidates'][idx]['associated_boxes']:
        old=c.cameras[old_t]
        old_points=signal._reduced(signal._points(old.frame,old.measure(old_index)['mask']))
        g,p,merged=signal._merge(g,p,old_points)
        check(merged['matched'],'source link')
    check(len(p)==trigger['points'],'initial point count')
    updates={v['t']:v for v in events if v['event']=='update' and t<v['t']<=end}
    check(not any(v['event']=='envelope' and v['geometry'] and t<v['t']<=end for v in events),
          'this probe needs a trajectory without an accepted envelope override')
    for i in range(t+1,end+1):
        m=c.cameras[i]
        if not m.boxes:
            continue
        g,p,q=signal.update(g,p,m.frame,m.rgb,m.boxes)
        check(q['matched']==(i in updates),'match at '+str(i))
        if i in updates:
            v=updates[i]
            check(len(p)==v['info']['points'] and q['index']==v['info']['index']
                  and abs(q['recall']-v['info']['recall'])<1e-7,'cloud at '+str(i))
            for k,z in v['geometry'].items():
                check(np.allclose(g[k],z,atol=1e-7,rtol=0),'geometry '+k)
    c.g,c.points=g,p
    return sorted(updates)


def main(run,rebuild,out):
    path=run/'active/events.jsonl'
    doc=load(rebuild/'rebuild.json')
    check(digest(path)==doc['input_sha'] and not doc['mask_differences'],'unverified source')
    events=list(map(json.loads,path.read_bytes().splitlines()))
    terminal=next(v for v in events if v['event']=='return_to_native' and v['reason']=='station_retry_exhausted')
    end=terminal['t']
    begin=max(i for i,v in enumerate(events) if v['event']=='round' and v['t']<=end)
    block=[v for v in events[begin:] if v['t']<=end]
    first,second=[v for v in block if v['event']=='station_failure']
    check(first['reason']=='geometry_changed' and second['reason']=='visibility'
          and first['station']==second['station'] and second['t']==end,'failure sequence')
    original,repair=[v for v in block if v['event']=='proposal']
    before,after=[v for v in block if v['event']=='station_order']
    trigger=next(v for v in events if v['event']=='trigger' and v['t']==block[0]['start'])
    check(not any(x['event']=='update' and first['t']<=x['t']<=end+1 for x in events),
          'intervening updates need sequential replay')
    c=Probe.__new__(Probe)
    c.obs={v['t']:v for v in events if v['event']=='obs'}
    c.cameras=[]
    hashes={r['t']:r['sha256'] for r in doc['frames']}
    for i in range(end+2):
        p=rebuild/f't{i}.npz'
        check(digest(p)==hashes[i],'frame mismatch')
        c.cameras.append(Camera(p))
    updates=reconstruct(run,events,c,trigger,first['t'])
    c.plan_doc=make_plan(original['plan'])
    c.round,c.uid,c.track,c.target=(c.plan_doc.round_id,c.plan_doc.uid,c.plan_doc.track_id,c.plan_doc.target)
    c.active_window=original['report']['sector90']['center']
    c.headings={c.track:SimpleNamespace(yaw=repair['report']['sector90']['semantic'])}
    c.logbook,c.invalid,c.failed_poses,c.waypoints=[],[],[],[]
    c.phase,c.mode,c.attempt='trip',load(run/'birth.json')['parameters']['CH4_FRAMING'],1
    c.cached,c.last_forward,c.fitted,c.saved_shots=None,None,set(),{}
    c.captures,c.visited={},{}
    c.policy=SimpleNamespace(_pointnav=intercept)
    c.begin,c.available=block[0]['start'],block[0]['budget']
    c.dst=out
    c.exposures=[dict(t=e['t'],station=e['slot'],pose=e['actual'],plan_key=c.plan_doc.key)
                 for e in block if e['event']=='exposure' and e['check']['valid'] and e['t']<first['t']]
    c.queue=before['queue'][len(c.exposures):]
    check(c.queue==after['queue'] and c.plan_doc.key==before['plan_key'],'station queue')
    c.step_at(first['t'])
    check(c.run_to_route()=='pointnav_requested' and c.attempt==2 and c.plan_doc.key==after['plan_key'],
          'did not reproduce first repair')
    route=next(e for e in block if e['event']=='route' and e['t']==first['t'])
    check(np.array_equal(c.waypoints,route['points']),'original route differs')
    c.step_at(end)
    check(c.advance()==4 and c.phase=='repair' and c.attempt==3,'unexpected branch')
    expected=[e for e in block if e['event']=='exposure' and e['t']==end][0]
    shot=next(e for e in c.logbook if e['event']=='exposure')
    check(not shot['check']['valid'] and shot['check']==expected['check'],'observed framing')
    check(digest(out/(shot['name']+'.png'))==digest(run/'active'/(expected['name']+'.png')),'exposure RGB')
    check(load(run/'executed.json')['actions'][end]==4,'level action differs')
    c.step_at(end+1)
    check(not c.boxes and c.level() is None and c.t-c.begin<c.available,'post-level state')
    outcome=c.run_to_route()
    result=dict(original_run=str(run),source_sha=doc['input_sha'],script=digest(__file__),
                updates=updates,points=len(c.points),first_plan_key=after['plan_key'],
                second_repair=outcome,events=c.logbook,attempt=c.attempt,remaining=c.available-(c.t-c.begin))
    save(out/'result.json',result)
    print('verified updates',updates,'cloud',len(c.points),'result',outcome)
    for v in c.logbook:
        if v['event'] in ('station_failure','station_order','return_to_native','route'):
            print(v)
        if v['event']=='proposal':
            print(v['t'],v['report']['reason'],v['plan']['goals'] if v['plan'] else None)


if __name__=='__main__':
    src,frames,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=False)
    main(src,frames,out)
