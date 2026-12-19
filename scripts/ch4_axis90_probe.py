"""Isolated live review segment: restored observations, discrete steering, no task STOP.
Compares a cached trigger only; never used in the scoring hook."""
from pathlib import Path
import json, os, random, shutil, subprocess, sys, time
from types import SimpleNamespace
import numpy as np
from ch4_first_plan import restore,read
import ch4_framing as hook
import ch4_live_signal as signal
from ch4_view_route import steer
import ch4_sector_live as live


class Probe(hook.Controller):
    def verify(self):
        for v in self.exposures:
            x,y,az,pitch=v['pose']
            proj=live.tg.frame(self.g,np.array([x,y]),az,pitch)
            if not proj:
                return self.finish('final_geometry_reject')
            v.update(revalidated=True,bbox=proj['bbox'])
        live.review.request(self.plan_doc,self.plan_doc.key,self.exposures,self.model)
        manifest=[{k:x for k,x in v.items() if k!='png'} for v in self.exposures]
        self.log('review_request',track=self.track,plan=self.plan_doc,views=manifest)
        return self.finish('ready_for_joint_review')

    def finish(self,reason):
        self.why=reason
        self.log('end_probe',reason=reason)
        return None


def main(root,ep,archive,out):
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    g,frames,obs,poses,target,trig,prefix=restore(ep,archive)
    t=trig['t']
    assert target=='sofa'
    out.mkdir(exist_ok=False)
    shutil.copyfile(ep/'identity.json',out/'identity.json')
    w=root/'experiments/aa_wave1_20261203_01'
    meta=read(w/'services/yolov7.json')
    sm=read(w/'services/sam.json')
    paths=read(w/'arms/ep83_A0/historical_runtime.json')['paths']
    weight=Path(meta['weight'])
    samweight=Path(sm['weight'])
    here=Path(__file__).resolve().parent
    sys.path[:]=[str(here),str(root/'checkout/beliefmapnav_failure_research/scripts'),
                 str(weight.parents[1]),*filter(None,paths)]
    import cv2,torch
    import probe_action_geometry as geo
    from ch4_axis90_sim import Replay
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    wd=out/'inference'
    wd.mkdir()
    (wd/'yolov7').symlink_to((Path(meta['cwd'])/'yolov7').resolve(),target_is_directory=True)
    os.chdir(wd)
    from vlfm.vlm import yolov7,sam
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    assert geo.checksum(weight)=='b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb'
    assert geo.checksum(samweight)=='6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f'
    assert geo.checksum(Path(yolov7.__file__))==meta['module_sha256']
    assert geo.checksum(Path(sam.__file__))==sm['module_sha256']
    yolo=yolov7.YOLOv7(str(weight.resolve()))
    seg=sam.MobileSAM(str(samweight))
    def detect(rgb):
        image=str_to_image(image_to_str(rgb,quality=90))
        boxes=live.detections(yolo.predict(image),'couch')
        for b in boxes:b['mask']=seg.segment_bbox(image.copy(),b['box'])>0
        return boxes
    # The review segment ends before the Qwen call; do not start any services.
    os.environ['OPENAI_BASE_URL']=''
    os.environ['BELIEFMAPNAV_LLM_MODEL']='unused'
    os.environ['CH4_OA_GPU']=os.environ['CUDA_VISIBLE_DEVICES']
    sim=Replay(root,ep,t,out)
    ctrl=Probe(out)
    actions=[]; collisions=[]
    stamp=time.monotonic()
    try:
        ctrl.signal=signal.LiveSignal('couch',None,ctrl.dst)
        ctrl.target='couch'
        ctrl.g=g
        ctrl.points=g.pop('surface')
        ctrl.f=g['focal']
        ctrl.frames=frames
        ctrl.track=trig['track']
        ctrl.round=1
        ctrl.t=ctrl.begin=t
        ctrl.available=min(96,499-t)
        ctrl.policy=SimpleNamespace(_climb_stair_over=True,_obstacle_map=None,
                     _pointnav=lambda pt,stop:np.array(steer(ctrl.yaw,np.subtract(pt,ctrl.xy))))
        ctrl.why=None
        while not ctrl.why:
            rgb,frame,yaw,pitch=sim.observe()
            ctrl.t=t+len(actions)
            ctrl.rgb,ctrl.xy,ctrl.yaw,ctrl.pitch=rgb,frame[0][:2],yaw,pitch
            if ctrl.t==t:
                assert np.allclose(ctrl.xy,frames[-1][0][:2],atol=1.e-4)
                ctrl.plan_round()
                a=ctrl.advance()
            else:
                ctrl.frames.append(frame)
                ctrl.boxes=detect(rgb)
                ctrl.log('obs',yaw=yaw,pitch=pitch,xy=ctrl.xy,boxes=[(v['box'],v['score']) for v in ctrl.boxes])
                a=ctrl.decide()
            if a is None:
                assert ctrl.why
                break
            assert a in (1,2,3,4,5)
            actions.append(int(a))
            hit=sim.act(int(a))
            if hit:collisions.append(ctrl.t)
            ctrl.log('executed',action=a,hit=bool(hit))
        with (out/'report.json').open('x') as f:
            json.dump(dict(commit=commit,cmd=sys.argv,prefix_sha=prefix['archive_sha256'],
                           limits='diagnostic branch; shortest-path steering; no STOP or final review',
                           mode=ctrl.mode,budget=ctrl.available,rounds=ctrl.round,why=ctrl.why,n=len(actions),actions=actions,
                           collisions=collisions,device=torch.cuda.get_device_name(),seed=0,
                           seconds=time.monotonic()-stamp,torch=torch.__version__,
                           stamps={str(p):geo.checksum(p) for p in [weight,samweight,Path(__file__)]}),f,indent=1)
        print(ctrl.why,len(actions),collisions,flush=True)
    finally:
        ctrl.close()
        sim.close()

if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
