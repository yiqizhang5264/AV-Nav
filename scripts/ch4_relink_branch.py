"""Diagnostic: hold native consent fixed, execute only the docking branch.

No full policy or semantic queries after fork. The retained native map is
approximated by the confirmed depth surface; the two dock surfaces are real.
Require steering invariant to all possible PointNav suggestions. Fail closed.
"""
import argparse
import math
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import ch4_relink as rel
from ch4_assoc_env import Lab, setup, load, save, check, digest, sha
from ch4_guard_rebuild import camera


class Exit(Exception):
    pass


class Probe(rel.Controller):
    def log(self,event,**values):
        self.events.append(dict(t=self.t,event=event,**values))

    def finish(self,reason):
        raise Exit(reason)

    def pointnav(self, waypoint, stop):
        check(not stop,'unverified native stop')
        acts=[rel.route.endpoint_action(a,self.yaw,waypoint-self.xy,self.free,self.xy,True,True)
              for a in range(4)]
        self.log('action_invariance',actions=acts,waypoint=waypoint)
        if len(set(acts))!=1 or acts[0] is None:
            raise Exit('depends_on_PointNav')
        return np.array(acts[0])


def run(a):
    data=load(a.rebuild/'rebuild.json')
    ref=Path(data['source_run'])
    path=ref/'active/events.jsonl'
    check(data['input_sha']==digest(path),'source')
    geom=load(a.checked)
    check(geom['mask_verified'] and geom['service_masks']==digest(a.rebuild/'exact_outline.npz')
          and geom['sha']==digest(path),'masks')
    serial=geom['serial']
    t0=geom['source_t']
    t1=next(r['t'] for r in geom['rows'] if r.get('linked'))
    source=[r for r in map(json.loads,path.read_bytes().splitlines()) if r['t']<=t1]
    def find(event,t):
        r,=[r for r in source if r['event']==event and r['t']==t]
        return r
    obs=[find('obs',t) for t in range(t1+1)]
    write,=[w for w in find('native_binding',t0)['queries'] if w.get('id')==serial]
    idx=write['index']
    check(write['result']=='committed' and find('native_bound',t0)['votes'][str(idx)]=='yes','consent')
    check(all(find('native_guard',t)['reason']=='approach' and obs[t]['floor']==obs[t0]['floor']
              and obs[t]['native_cloud'] for t in range(t0,t1+1)),'interrupted approach')
    check(all(r['live_ids']==[serial] for r in source if r['event']=='native_binding' and r['t']>=t0),
          'replaced consent')
    c=Probe.__new__(Probe)
    c.frames,c.events,c.bank,c.edges,c.tried=[],[],[],[],set()
    c.ids,c.mode,c.phase,c.after_stall=[serial],'stable_route','native',False
    c._pending_reconciliation=None
    c.floor=NS(_look_for_downstair_flag=False)
    masks=np.load(a.rebuild/'exact_outline.npz')
    for t,row in enumerate(obs):
        item=a.rebuild/f't{t}.npz'
        check(digest(item)==data['frames'][t]['sha256'],'frame integrity')
        with np.load(item) as d:
            frame=tuple(d[k] for k in ('pose','axes','depth'))
            c.frames.append(frame)
            c.xy,c.f,c.yaw,c.pitch,c.t=frame[0][:2],float(d['f']),row['yaw'],row['pitch'],t
            c.boxes=[]
            if row['boxes']:
                mat=masks[str(t)].reshape(-1,480,640)
                c.boxes=[dict(box=b,mask=m) for b,m in zip(d['boxes'],mat)]
            if t==t0:
                check(rel.rec.digest(rel.rec.outline(d['rgb'],c.boxes[idx]['mask']))==write['mask_digest'],'input')
                frozen=rel.ev.observation(frame,c.boxes[idx],c.f)
                initial=rel.ev.TriggerView('',id(c.floor),t0,idx,frozen)
                pts=rel.ev.signal._reduced(rel.rec.points(frozen))
                token=rel.Pending((),serial,write['mask_digest'],initial,pts)
    category=load(ref/'identity.json')['category']
    native=rel.revoke.native_surface(frozen,.88)
    obj=NS(clouds={category:np.c_[native,np.ones(len(native))]},has_object=lambda k:k==category)
    c.policy=NS(_camera_height=.88,_target_object=category,_pitch_angle_offset=30.,_called_stop=False,
                _done_initializing=True,_climb_stair_over=True,_obstacle_map=c.floor,_object_map=obj,
                _pointnav=c.pointnav)
    check(c._link_later(token,find('native_guard',t1)['goal'],rel.conflict.overlap(native,native),native),
          'link no longer supported')
    setup(a.root,ref,a.out)
    from vlfm.utils.geometry_utils import xyz_yaw_pitch_roll_to_extrinsic as transform
    lab=Lab(ref,a.out)
    try:
        origin=float(lab.obs['gps'][1])
        lab.replay(t1)
        for s in ('rgb','depth','gps','compass'):
            sensor=lab.obs[s][None]
            check(sha(str((sensor.dtype.str,sensor.shape)).encode()+sensor.tobytes())==lab.records[t1]['pre'][s],s)
        reason='limit'
        try:
            for _ in range(c.available):
                before=c.xy.copy()
                act=c.begin_dock() if c.t==t1 else c.dock()
                c.log('decision',xy=c.xy,yaw=c.yaw,pitch=c.pitch,action=act)
                (a.out/f'view_{c.t}.png').write_bytes(rel.live.shot_data(lab.obs['rgb']))
                if act is None:
                    raise Exit('handoff')
                if act==0:
                    check(c.policy._called_stop and any(v['event']=='stop_approved' and v['t']==c.t
                          for v in c.events),'uncertified')
                lab.execute(int(act),'conditional_measured_dock')
                if act==0:
                    reason='stop'
                    break
                c.t+=1
                gps=lab.obs['gps']
                c.xy=np.array([-gps[2],-gps[0]],float)
                c.after_stall=act==1 and math.dist(c.xy,before)<.1
                if c.after_stall:
                    c.edges.append((before,c.yaw))
                c.yaw=math.degrees(float(lab.obs['compass'][0]))
                c.pitch+=30*((act==4)-(act==5))
                c.frames.append(camera(lab.obs,dict(xy=c.xy,yaw=c.yaw,pitch=c.pitch),origin,transform))
        except Exit as ex:
            reason=str(ex)
        result=dict(kind='conditional measured docking, fixed authorization, no later semantic/map updates',
                    source=str(ref),evidence=digest(a.checked),script=digest(__file__),fork=t1,
                    source_t=t0,reason=reason,events=c.events,outcome=lab.report())
        save(a.out/'branch.json',result)
        print(reason,result['outcome']['metrics'],result['outcome']['actions'][t1:])
    finally:
        lab.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','rebuild','checked','out'):
        p.add_argument(name,type=Path)
    run(p.parse_args())
