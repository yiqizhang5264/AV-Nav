"""Rebuild independent per-station RGB-D clouds. No semantic sensor and no future mask fusion."""
import hashlib
import json
import math
from pathlib import Path
import sys
import random
import numpy as np
from PIL import Image
from ch4_live_signal import _surface, F
from ch4_axis90_sim import Replay
from ch4_framing_review import make

def read(p):
    return json.loads(p.read_bytes())

def sha(b):
    return hashlib.sha256(b).hexdigest()

def capture(root,episode,probe,out):
    plan,views,request=make(probe,'Qwen/Qwen3.5-9B')
    assert {v['station'] for v in views}==set('ABC')
    records=[json.loads(s) for s in (probe/'active/events.jsonl').read_bytes().splitlines()]
    a=read(probe/'report.json')
    assert a['actions']==[e['action'] for e in records if e['event']=='executed']
    out.mkdir(exist_ok=False,parents=True)
    start=records[0]['t']
    w=root/'experiments/aa_wave1_20261203_01'
    meta=read(w/'services/sam.json')
    paths=read(w/'arms/ep83_A0/historical_runtime.json')['paths']
    weight=Path(meta['weight'])
    src=Path(__file__).resolve().parent
    sys.path[:]=[str(src),str(root/'checkout/beliefmapnav_failure_research/scripts'),
                 str(weight.parents[1]),*filter(None,paths)]
    import cv2,torch
    import probe_action_geometry as geo
    from vlfm.vlm import sam
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    assert geo.checksum(weight)==a['stamps'][str(weight)]
    assert geo.checksum(Path(sam.__file__))==meta['module_sha256']
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    segment=sam.MobileSAM(str(weight))
    sim=Replay(root,episode,start,out)
    result=dict(commit=a['commit'],uid=plan.uid,request_sha=sha(request),sam_sha256=geo.checksum(weight),
                actions_sha=sha(bytes(a['actions'])),views={},focal=F)
    branch={}
    times={v['t']:v for v in views}
    try:
        for n in range(len(a['actions'])+1):
            t=n+start
            if t in times:
                v=times[t]
                rgb,(xyz,axes,depth),yaw,pitch=sim.observe()
                assert sha(rgb.tobytes())==v['rgb_sha256']
                assert np.allclose(v['pose'],[*xyz[:2],yaw,pitch],atol=.0001)
                obs=next(e for e in records if e['event']=='obs' and e['t']==t)
                assert len(obs['boxes'])==1, 'Need explicit unique detection assignment'
                im=str_to_image(image_to_str(rgb,quality=90))
                station=v['station']
                boxes={station:obs['boxes'][0][0]}
                if station=='A':
                    # Human-selected nearby distractor for a negative control only.
                    # Excluded from inference and all VLM requests.
                    boxes['A_alt']=[3,10,245,175]
                for tag,box in boxes.items():
                    raw=segment.segment_bbox(im.copy(),box)>0
                    cleaned=_surface((xyz,axes,depth),dict(box=box,mask=raw))
                    mask=raw.squeeze().astype(bool) if cleaned is None else cleaned
                    y,x=np.where(mask)
                    assert len(y)>0
                    bounds=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
                    logged=[e['info']['bbox'] for e in records if e['event']=='update' and e['t']==t]
                    if tag==station and logged:
                        assert logged==[bounds],(tag,logged,bounds)
                    item=dict(t=t,bbox=bounds,box=box,logged_mask_bounds=logged if tag==station else [],
                              pixels=int(len(x)),surface=cleaned is not None,rgb=v['rgb_sha256'],
                              mask_sha=sha(mask.tobytes()),depth_sha=sha(depth.tobytes()))
                    result['views'][tag]=item
                    print(tag,item,flush=True)
                    np.savez_compressed(out/(tag+'.npz'),rgb=rgb,depth=depth,pose=xyz,axes=axes,mask=mask,
                                        raw_mask=raw.squeeze(),f=F,t=t,box=box)
                branch[f't{t}']=a['actions'][:n]
            if n<len(a['actions']):
                hit=sim.act(a['actions'][n])
                assert bool(hit)==(t in a['collisions']),t
    finally:
        sim.close()
    assert len(branch)==3
    (out/'branches.json').write_text(json.dumps(dict(t=start,branches=branch)))
    (out/'capture.json').write_text(json.dumps(result,indent=1))

if __name__=='__main__':
    capture(*(Path(s).resolve() for s in sys.argv[1:]))
