"""Isolated, conditional one-look probe at an authorized docking pose.
The online entry point is untouched. Use the original controller to decide STOP.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import ch4_assoc_policy as assoc
import ch4_evidence as active
import ch4_key_view as key
import ch4_sector_live as live
import ch4_station_retry_probe as probe
from ch4_assoc_env import Lab, setup, check, load, save, sha, digest
from ch4_guard_rebuild import camera
from ch4_guard_check import Camera


def projectable(points,pose,axes,f):
    x,y,z=((points-pose)@axes).T
    depth=(z>=.5)&(z<5)
    u=320+f*x/np.maximum(z,.01)
    v=240+f*y/np.maximum(z,.01)
    ok=depth&(u>=0)&(u<640)&(v>=0)&(v<480)
    return dict(total=len(z),inside=int(ok.sum()),below=int((depth&(v>=480)).sum()),
                above=int((depth&(v<0)).sum()),invalid_z=int((~depth).sum()),
                fraction=float(ok.mean()))


def aim(c,transform):
    # Only cloud positions, real odometry and camera calibration are available.
    # Compare staying level to one adjacent pitch adjustment before measuring support.
    p=c.frames[-1][0]
    choices=[]
    for change,action in ((0,None),(-30,5),(30,4)):
        pitch=c.pitch+change
        if abs(pitch)>60:continue
        r=transform(p,math.radians(c.yaw),math.radians(-pitch),0)[:3,:3].T
        a,b=[projectable(cloud,p,r,c.f) for cloud in (c.points,c.shared)]
        choices.append(dict(pitch=pitch,action=action,legacy=a,shared=b,
                            score=min(a['fraction'],b['fraction'])))
    needs=any(choices[0][k]['fraction']<.10 or choices[0][k]['inside']<min(20,choices[0][k]['total'])
              for k in ('legacy','shared'))
    chosen=max(choices,key=lambda q:q['score']) if needs else choices[0]
    return chosen,choices


class End(Exception):
    pass


class Probe(key.Controller):
    def dock_pitch(self,delta,clearance):
        # This isolated diagnostic already executed its one measured look.
        return None

    def log(self,event,**kw):
        self.trace.append(dict(t=self.t,event=event,**kw))

    def finish(self,reason):
        raise End(reason)

    def motor(self,*args):
        raise End('translation_required')


def grid_at(c):
    vol=live.local._Volume(c.g,c.xy,local_floor=c.local_floor)
    keys,trail=live.local._keys(c.frames,np.asarray(c.g['center']),c.g['height'])
    for i in keys:vol.integrate(*c.frames[i])
    grid,approved=c.stand_grid(vol,trail,{})
    clear=min(np.linalg.norm(approved-c.xy,axis=1),default=1.e6)
    return grid,float(clear)


def restore(a,c):
    path=a.run/'active/events.jsonl'
    rebuilt=load(a.archive/'rebuild.json')
    check(rebuilt['input_sha']==digest(path),'wrong replay')
    for d in rebuilt['frames']:
        if d['t']<=a.step:
            check(digest(a.archive/('t%d.npz'%d['t']))==d['sha256'],'modified frame')
    ev=[e for e in map(json.loads,path.read_bytes().splitlines()) if e['t']<=a.step]
    def get(name,t):
        rows=[e for e in ev if e['event']==name and e['t']==t]
        check(len(rows)==1,(name,t))
        return rows[0]
    c.cameras=[Camera(a.archive/f't{i}.npz') for i in range(a.step+1)]
    obs=[get('obs',t) for t in range(a.step+1)]
    accepted=next(e for e in reversed(ev) if e['event']=='early_confirmed')
    t=accepted['t']
    tr=next(e for e in reversed(ev) if e['event']=='trigger' and e['t']<=t)
    anchor=tr['t']
    check(get('review',t)['verdict']=='positive' and len(accepted['completed'])==1,'authorization')
    check(not any(e['event'] in ('return_to_native','blocked_forward') and t<=e['t']<a.step for e in ev),'stale')
    check(all(o['floor']==obs[t]['floor'] for o in obs[anchor:]),'floor changed')
    q=get('review_request',t)['views'][0]
    check(q['plan_key']==accepted['plan_key'] and q['t']==t,'plan')
    req=get('semantic_request',t)
    proof=next(r for r in map(load,a.run.parent.glob('services/*/qwen/call_*.json'))
               if r['request_sha']==req['request_sha'])
    check(proof['images']==[digest(a.run/'active'/(q['name']+'.png'))] and
          proof['reply']==get('semantic_response',t)['answer'],'review binding')
    camera_list=c.cameras
    probe.reconstruct(a.run,ev,c,tr,t)
    evidence=get('association',t)
    h=evidence['evidence']
    check(h['status']=='linked' and h['source_t']==anchor and len(camera_list[t].boxes)==1,'link')
    ref=active.TriggerView(tr['track'],0,anchor,h['source_index'],camera_list[anchor].measure(h['source_index']))
    current=camera_list[t].measure(0)
    new,pairs,views=active.history_link(ref,current)
    check(sha(current['mask'].tobytes())==evidence['mask_sha'][0] and
          sha(current['depth'].tobytes())==evidence['depth_sha'][0] and
          json.loads(json.dumps(new,default=live.conv))==h,'different historical association')
    c.shared=assoc.shared_cloud(views,new,pairs)
    check(len(c.shared)==req['points'] and len(c.points)==req['original_points'],'counts')
    c.phase='dock'
    c.policy=SimpleNamespace(_called_stop=False)
    c.stalled=[]
    c.trace=[]
    c.track,c.round=accepted['track'],accepted['rid']
    c.plan_doc=SimpleNamespace(key=accepted['plan_key'])
    c.accepted=(c.track,c.plan_doc.key,c.round)
    c.authorized=True
    c.begin=anchor
    c.available=next(e['budget'] for e in ev if e['event']=='round' and e['t']==anchor)
    c.f=camera_list[t].f
    c.dock_goal=None
    c.frames=[m.frame for m in camera_list[:t]]
    history=[]
    for i in range(t,a.step+1):
        rec=get('stand_check',i)
        o=obs[i]
        c.t,c.xy,c.yaw,c.pitch=i,np.array(o['xy']),o['yaw'],o['pitch']
        c.frames.append(camera_list[i].frame)
        grid,clear=grid_at(c)
        c.free=grid if i==t else grid&c.free
        cell=live.route.cell(c.xy)
        delta=live.route.turn(live.heading(*(c.g['center']-c.xy))-c.yaw)
        row=dict(t=i)
        for k,cloud in [('legacy',c.points),('shared',c.shared)]:
            v=assoc.safety(cloud,c.frames[-1],c.f,c.xy,grid[cell],delta,clear)
            for name,val in v.items():
                check(abs(val-rec[k][name])<1.e-6,(i,k,name,val,rec[k][name]))
            row[k]=v
        history.append(row)
    check(c.free[cell] and row['legacy']['valid'] and not row['shared']['valid'],'wrong failure')
    check(c.t+1-c.begin<c.available,'insufficient budget')
    save(a.out/'reconstruction.json',dict(history=history,source=digest(path),mask_sha=evidence['mask_sha'],
         request_sha=req['request_sha'],legacy_sha=sha(c.points.tobytes()),shared_sha=sha(c.shared.tobytes())))
    return obs[-1]


def run(a):
    setup(a.root,a.run,a.out)
    from vlfm.utils.geometry_utils import xyz_yaw_pitch_roll_to_extrinsic as transform
    c=Probe.__new__(Probe)
    original=restore(a,c)
    lab=Lab(a.run,a.out)
    try:
        origin_z=float(lab.obs['gps'][1])
        lab.replay(a.step)
        for k in ('rgb','depth','gps','compass'):
            v=lab.obs[k][None]
            check(sha(str((v.dtype.str,v.shape)).encode()+v.tobytes())==lab.records[a.step]['pre'][k],k)
        frame=camera(lab.obs,original,origin_z,transform)
        check(all(np.array_equal(x,y) for x,y in zip(frame,c.frames[-1])),'fork camera')
        before_gps=lab.obs['gps'].copy()
        before_heading=lab.obs['compass'].copy()
        (a.out/'level.png').write_bytes(live.shot_data(lab.obs['rgb']))
        selected,choices=aim(c,transform)
        save(a.out/'selection.json',dict(selected=selected,candidates=choices))
        check(selected['action'] in (4,5),'no tilt selected')
        check(not lab.execute(selected['action'],'conditional_pitch'),'unexpected collision')
        c.t+=1
        c.pitch=selected['pitch']
        check(np.allclose(before_gps,lab.obs['gps'],atol=1.e-6) and
              np.allclose(before_heading,lab.obs['compass'],atol=1.e-6),'agent moved')
        frame=camera(lab.obs,dict(xy=c.xy,yaw=c.yaw,pitch=c.pitch),origin_z,transform)
        c.frames.append(frame)
        _,measured,physical_yaw,physical_pitch=lab.observe()
        check(abs(physical_pitch-c.pitch)<.01 and abs(live.route.turn(physical_yaw-c.yaw))<.01 and
              np.allclose(measured[1],frame[1],atol=1.e-5),'physical camera orientation')
        (a.out/'adjusted.png').write_bytes(live.shot_data(lab.obs['rgb']))
        np.savez_compressed(a.out/'adjusted.npz',pose=frame[0],axes=frame[1],depth=frame[2],
                            legacy=c.points,shared=c.shared,f=c.f)
        action=None
        try:
            action=c.dock()
            reason='controller_stop' if action==0 else 'other_action'
        except End as err:
            reason=str(err)
        if action==0:
            check(c.policy._called_stop and c.trace[-1]['event']=='stop_approved','not authorized')
            lab.execute(0,'approved_dock')
        data=dict(fork=a.step,diagnostic=True,yaw_deg=physical_yaw,pitch_deg=physical_pitch,
                  xy=c.xy,trace=c.trace,reason=reason,selected=selected,
                  branch=lab.actions[a.step:],result=lab.report())
        save(a.out/'result.json',json.loads(json.dumps(data,default=live.conv)))
        print(reason,data['branch'],data['result']['metrics'],flush=True)
    finally:
        lab.close()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('root','run','archive','out'):
        cli.add_argument(name,type=lambda s:Path(s).resolve())
    cli.add_argument('--step',required=True,type=int)
    run(cli.parse_args())
