"""Run the restored review algorithm, gated verification and feedback docking inside Habitat-Lab."""
from pathlib import Path
import argparse,os,sys,random,time,subprocess,json,math
from types import SimpleNamespace
import numpy as np
from ch4_assoc_env import Lab,setup,load,save,sha,digest,check
import ch4_assoc_policy as link
from ch4_first_plan import restore
from ch4_sector_live import detections,shot_data
from ch4_view_route import steer
from ch4_assoc_review import MODEL


class Trial(link.Controller):
    def finish(self,reason):
        self.why=reason
        self.log('end',reason=reason)
        return None


def detector(root,work):
    # The reference deployment uses a separately pinned service for perception.
    # Resolve just this package against the frozen service, not the policy tree.
    import vlfm.vlm
    service=load(root/'experiments/aa_wave1_20261203_01/services/yolov7.json')
    package=Path(service['weight']).parents[1]/'vlfm/vlm'
    check((Path(service['cwd'])/'yolov7').resolve()==(work/'yolov7').resolve(),'YOLO modules')
    vlfm.vlm.__path__=[str(package)]
    from vlfm.vlm import yolov7,sam
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    check(digest(sys.modules['vlfm.vlm.server_wrapper'].__file__)==
          '519b3680ba6d34d27dccdcc17544884e195d2b6bfd5b01357c6a39096d2a8e2b','image codec')
    models=[]
    paths={}
    for k,mod,cls in [('yolov7',yolov7,yolov7.YOLOv7),('sam',sam,sam.MobileSAM)]:
        meta=load(root/('experiments/aa_wave1_20261203_01/services/'+k+'.json'))
        check(digest(mod.__file__)==meta['module_sha256'],'different perception module')
        weight=Path(meta['weight'])
        paths[k]=digest(weight)
        check(paths[k] in ('b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb',
                         '6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f'),'weights')
        models.append(cls(str(weight.resolve())))
    yolo,seg=models
    def detect(image,target):
        im=str_to_image(image_to_str(image,quality=90))
        boxes=detections(yolo.predict(im),target)
        for b in boxes:b['mask']=seg.segment_bbox(im.copy(),b['box'])>0
        return boxes
    return detect,paths


def nav(work,cfg,ctrl,native):
    import torch
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    from replay_blacklist_pointnav import original_method,PINNED,WEIGHT
    for f,expected in PINNED.items():check(digest(work/f)==expected,'source differs '+f)
    path=work/cfg.pointnav_policy_path
    check(digest(path)==WEIGHT,'PointNav weights')
    fn=original_method(work,torch,np)
    for mod in ['vlfm.policy.utils.pointnav_policy','vlfm.obs_transformers.utils','vlfm.utils.geometry_utils']:
        check(digest(sys.modules[mod].__file__)==PINNED[mod.replace('.','/')+'.py'],'pointnav import')
    p=SimpleNamespace(_climb_stair_over=True,_obstacle_map=None,_called_stop=False,
        _depth_image_shape=tuple(cfg.depth_image_shape),_pointnav_stop_radius=cfg.pointnav_stop_radius,
        _policy_info={},_stop_action=torch.tensor([[0]],device='cuda'),_last_goal=np.zeros(2),
        _pointnav_policy=WrappedPointNavResNetPolicy(str(path)))
    def act(goal,stop):
        if not native and ctrl.phase!='dock':
            return np.array(steer(ctrl.yaw,np.subtract(goal,ctrl.xy)))
        p._num_steps=ctrl.t
        reset=bool(np.linalg.norm(p._last_goal-goal)>.1)
        with torch.inference_mode():action=fn(p,goal,stop=stop)
        ctrl.log('pointnav',goal=goal,reset=reset,action=int(action.item()),polar=p._policy_info['rho_theta'])
        return action
    p._pointnav=act
    return p,dict(weights=WEIGHT,source=PINNED,training=p._pointnav_policy.policy.training)


def reviewer(args,raw):
    dest=args.out/'qwen.json'
    request=sha(raw)
    if args.cache:
        answer=load(args.cache)
        check(answer['request_sha']==request and answer['arm']=='linked_semantics','no exact cache match')
        save(dest,dict(request_sha=request,cache=str(args.cache),cache_sha=digest(args.cache),reply=answer['reply']))
    else:
        cpu=load(args.assoc/'cpu01/environment.json')
        binary='/home/zyq/miniconda3/envs/strive-qwen/bin/python'
        script=Path(__file__).resolve().with_name('ch4_assoc_infer.py')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                 OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',PYTHONPATH=str(args.assoc/'cpu_mirror'))
        env.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD',None)
        with (args.out/'qwen.log').open('xb') as f:
            subprocess.run(['nice','-n','8',binary,'-uB',str(script),cpu['model'],str(dest)],
                           env=env,input=raw,timeout=780,check=True,stdout=f,stderr=subprocess.STDOUT)
        answer=load(dest)
    check(answer['request_sha']==request,'unbound reply')
    return answer['reply']


def run(a):
    root,ep,out=a.root,a.ep,a.out
    g,frames,obs,poses,category,trig,archive=restore(ep,a.archive)
    check(digest(a.archive/'frames.npz')==archive['archive_sha256'],'archive')
    fork=trig['t']
    setup(root,ep,out)
    import cv2,torch
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    os.environ.update(OPENAI_BASE_URL='',BELIEFMAPNAV_LLM_MODEL=MODEL,CH4_FRAMING='stable_route')
    env=Lab(ep,out)
    c=Trial(out)
    try:
        env.replay(fork)
        rgb,fr,yaw,pitch=env.observe()
        check(sha(str((rgb.dtype.str,rgb[None].shape)).encode()+rgb.tobytes())==env.records[fork]['pre']['rgb'],'fork')
        check(math.dist(fr[0],frames[-1][0])<.001,'pose at fork')
        work=ep/'workspace'
        detect,weights=detector(root,work)
        c.policy,point=nav(work,env.cfg.habitat_baselines.rl.policy,c,a.native)
        save(out/'settings.json',dict(orientation='v1',seed=0,task_seed=100,torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),pointnav=point,perception=weights,native_trip=a.native,
            cache=str(a.cache) if a.cache else None,negative_control=a.inject,fork=fork,
            original_prefix=sha(bytes(env.actions)),archive=archive['archive_sha256']))
        c.why=None
        c.target={'sofa':'couch'}.get(category,category)
        c.signal=link.signal.LiveSignal(c.target,None,c.dst)
        c.g=g
        c.points=g.pop('surface')
        c.f=g['focal']
        c.frames=frames
        c.track=trig['track']
        c.round=1
        c.t=c.begin=fork
        c.available=min(96,499-fork)
        c.sender=lambda raw:reviewer(a,raw)
        if a.inject:
            def fault(views,manifest):
                with np.load(a.assoc/'cap09/A_alt.npz',allow_pickle=False) as alt:
                    check(sha(alt['rgb'].tobytes())==manifest[0]['rgb_sha256'] and
                          np.array_equal(views['A']['depth'],alt['depth']),'distractor image mismatch')
                    return dict(views,A=dict(views['A'],mask=alt['mask']))
            c.fault=fault
        start=time.monotonic()
        while not env.env.episode_over:
            rgb,fr,yaw,pitch=env.observe()
            c.t=len(env.actions)
            c.rgb,c.xy,c.yaw,c.pitch=rgb,fr[0][:2],yaw,pitch
            c.policy._observations_cache=dict(robot_xy=c.xy,robot_heading=math.radians(yaw),
                nav_depth=torch.from_numpy(env.obs['depth'][None]).cuda())
            if c.t==fork:
                c.plan_round()
                action=c.advance()
            else:
                c.frames.append(fr)
                c.boxes=detect(rgb,c.target)
                c.log('obs',yaw=yaw,pitch=pitch,xy=c.xy,boxes=[(b['box'],b['score']) for b in c.boxes])
                action=c.decide()
            if action is None:
                check(c.why,'empty decision')
                break
            action=int(action)
            if action==0:
                check(c.authorized and c.phase=='dock' and c.policy._called_stop,'unsafe STOP')
                (out/'stop.png').write_bytes(shot_data(rgb))
                np.savez_compressed(out/'stop_inputs.npz',pose=fr[0],axes=fr[1],depth=fr[2],
                                    historical=c.points,shared=c.shared,f=c.f)
            hit=env.execute(action,c.phase)
            c.log('executed',action=action,hit=hit)
            if hit and c.phase=='dock':
                c.finish('collision')
                break
            if action==0:c.why='stop'
        summary=env.report()
        summary.update(reason=c.why,verified_at=c.verification_t,authorized=c.authorized,
            fork=fork,review_budget=c.available,rounds=c.round,elapsed=time.monotonic()-start,
            uid=c.uid,scope='Recorded prefix, live review branch, Habitat-Lab Env, policy-driven terminal only')
        save(out/'result.json',summary)
        print(c.why,len(env.actions),summary['metrics'],env.collisions,flush=True)
    finally:
        c.close()
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','ep','archive','assoc','out']:p.add_argument(k,type=lambda s:Path(s).resolve())
    p.add_argument('--native',action='store_true',help='Also use native PointNav during the trip, starting from reset')
    p.add_argument('--cache',type=lambda s:Path(s).resolve())
    p.add_argument('--inject',action='store_true',help='Negative control, swap first independently measured mask')
    run(p.parse_args())
