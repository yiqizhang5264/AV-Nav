"""Conditional one-station Habitat branch, with actual actions and fresh local inference.

Only the slot is designated. No synthetic views, snapping, object labels, target
positions, geodesic queries or policy action replay after the fork.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import numpy as np

import ch4_evidence as active
import ch4_key_view as feature
import ch4_sector_live as live
import ch4_visibility_audit as audit
from ch4_assoc_env import Lab,check,digest,save,setup,sha
from ch4_assoc_run import nav
from ch4_guard_rebuild import camera
from ch4_station_sensors import Sensors


class End(Exception):
    pass


class Branch(feature.Controller):
    def finish(self,reason):
        self.log('branch_end',reason=reason)
        raise End(reason)

    def reconsider_at_station(self):
        # The chosen station is fixed for this experiment. No orientation-model
        # replanning to an unrelated slot or another round after the exposure.
        return False

    def exposure_check(self):
        p,R,d=self.frames[-1]
        np.savez_compressed(self.dst/f'view_{self.t}.npz',pose=p,axes=R,depth=d,
            pre=self.source,history=self.points,f=self.f,
            masks=np.asarray([b['mask'] for b in self.boxes],bool))
        return super().exposure_check()


def restore(a,c):
    # Only run the causal comparison; never execute the audit oracle renderer.
    saved=sys.argv[:]
    try:
        sys.argv.extend(['--measured-pose','--local-floor','--ray-regions'])
        _,s=audit.capture(audit.run,a.run,a.rebuild,a.out/'reference',a.step,True)
    finally:
        sys.argv[:]=saved
    prior=s['plan']
    check(prior is not None and a.slot in prior.representatives and prior.uid==c.uid,
          'no such designated station in reconstructed plan')
    tr=s['tr']
    history=[e for e in s['ev'] if e['t']<=a.step]
    obs={e['t']:e for e in history if e['event']=='obs'}
    epoch=next(e for e in history if e['event']=='round' and e['t']==tr['t'])
    check(all(obs[i]['floor']==obs[a.step]['floor'] for i in range(tr['t'],a.step+1)),'floor changed')
    c.target=prior.target
    c.signal=c.signal_type(c.target,c.port,c.dst)
    c.floor=object()
    c.track,c.round=tr['track'],tr['rid']
    c.lineage=set(map(tuple,tr['lineage']))
    c.begin=tr['t']
    c.available=min(epoch['budget'],499-c.begin)
    c.designated=(a.slot,prior.goals['ABC'.index(a.slot)])
    def set_at(t):
        cam=s['cameras'][t]
        c.t=t
        c.frames=list(s['frames'][:t+1])
        c.f,c.rgb,c.boxes=cam.f,cam.rgb,cam.boxes
        c.xy=np.asarray(obs[t]['xy'],float)
        c.yaw,c.pitch=obs[t]['yaw'],obs[t]['pitch']
    set_at(c.begin)
    c.g,c.points=s['c'].g,s['c'].points
    c.plan_round()
    check(c.trigger_geometry is not None,'missing independent trigger mask')
    c.preparing=False
    set_at(a.step)
    c.log('restore',track=c.track,slot=a.slot,nominal=c.designated[1],trigger_t=c.begin,
          remaining=c.available-(c.t-c.begin),points=len(c.points),xy=c.xy,yaw=c.yaw,pitch=c.pitch,
          update_deltas=len(s['offsets']),source_sha=s['doc']['input_sha'])
    (c.dst/'fork.png').write_bytes(live.shot_data(c.rgb))


def run(a):
    setup(a.root,a.run,a.out)
    import torch
    from vlfm.utils.geometry_utils import xyz_yaw_pitch_roll_to_extrinsic as transform
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic=True
    os.environ['CH4_FRAMING']='stable_route'
    c=Branch(a.out)
    lab=None
    try:
        restore(a,c)
        sensors_rgb=c.rgb
        lab=Lab(a.run,a.out)
        origin_z=float(lab.obs['gps'][1])
        lab.replay(a.step)
        for k in ('rgb','depth','gps','compass'):
            v=lab.obs[k][None]
            check(sha(str((v.dtype.str,v.shape)).encode()+v.tobytes())==lab.records[a.step]['pre'][k],k)
        prefix_path=lab.path
        c.policy,model=nav(a.run/'workspace',lab.cfg.habitat_baselines.rl.policy,c,True)
        sensors=Sensors(a.run,a.chat,a.vision,a.out)
        c.sender=sensors.send
        save(a.out/'settings.json',dict(fork=a.step,pointnav=model,pointnav_reset=True,seed=0,
             gpu=torch.cuda.get_device_name(),torch=torch.__version__,slot=a.slot,
             controller_sha=digest(feature.__file__),prefix_actions_sha=sha(bytes(lab.actions)),
             mode=c.mode,conditional_station=True))
        reason='episode_over'
        while not lab.env.episode_over:
            c.t=len(lab.actions)
            y,_,x=lab.obs['gps']
            c.xy=np.array([-x,-y],float)
            c.yaw=math.degrees(float(lab.obs['compass'].item()))
            c.rgb=np.ascontiguousarray(lab.obs['rgb'])
            fr=camera(lab.obs,dict(xy=c.xy,yaw=c.yaw,pitch=c.pitch),origin_z,transform)
            if c.t==a.step:
                check(all(np.array_equal(x,y) for x,y in zip(fr,c.frames[-1])) and
                      np.array_equal(c.rgb,sensors_rgb),'fork RGB-D pose')
            else:
                c.frames.append(fr)
                c.boxes=sensors.infer(c.rgb,c.target)
            c.policy._observations_cache=dict(robot_xy=c.xy,robot_heading=math.radians(c.yaw),
                nav_depth=torch.from_numpy(lab.obs['depth'][None]).cuda())
            c.log('obs',xy=c.xy,yaw=c.yaw,pitch=c.pitch,boxes=[[b['box'],b['score']] for b in c.boxes])
            try:
                # t=fork has already been integrated. Subsequent observations use
                # the deployed active tracker. End at return-to-native boundary.
                action=c.advance() if c.t==a.step else active.Controller.decide(c)
            except End as e:
                reason=str(e)
                break
            check(action is not None,'no controller action')
            action=int(action)
            if action==0:
                check(c.phase=='dock' and c.policy._called_stop and c.authorized and not c.queue
                      and c.accepted==(c.track,c.plan_doc.key,c.round) and sensors.calls,'unauthorized STOP')
                (a.out/'stop.png').write_bytes(live.shot_data(c.rgb))
                reason='stop'
            hit=lab.execute(action,c.phase)
            c.log('executed',action=action,hit=hit,xy=c.xy,yaw=c.yaw,pitch=c.pitch)
            c.pitch+={4:30,5:-30}.get(action,0)
        result=lab.report()
        result.update(diagnostic=True,fork=a.step,slot=a.slot,verified_at=c.verification_t,
                      reason=reason,uid=c.uid,branch_actions=lab.actions[a.step:],
                      branch_m=lab.path-prefix_path,branch_collisions=[t for t in lab.collisions if t>=a.step],
                      receipts=len(sensors.calls),authorized=c.authorized)
        save(a.out/'result.json',result)
        print(reason,result['branch_actions'],result['metrics'],flush=True)
    except Exception as e:
        save(a.out/'failure.json',dict(t=c.t,error=repr(e)))
        raise
    finally:
        c.close()
        if lab is not None:lab.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('run','out','chat','vision','rebuild'):
        parser.add_argument('--'+k,type=lambda x:Path(x).resolve(),required=True)
    parser.add_argument('--root',type=Path,
                        default=Path('/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research'))
    parser.add_argument('--step',type=int,required=True)
    parser.add_argument('--slot',choices=list('ABC'),required=True)
    run(parser.parse_args())
