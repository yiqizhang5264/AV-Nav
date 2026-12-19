"""Frozen first-view RGB only. Detect all couch boxes, then estimate each direction."""
import os,json,sys,hashlib,subprocess
from pathlib import Path

def main(root,source,out):
    import numpy as np
    from PIL import Image
    from ch4_oa_live import Engine,yaw
    w=root/'experiments/aa_wave1_20261203_01'
    read=lambda p:json.loads(p.read_bytes())
    meta=read(w/'services/yolov7.json')
    paths=read(w/'arms/ep83_A0/historical_runtime.json')['paths']
    weight=Path(meta['weight'])
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(weight)=='b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb'
    summary=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                 command=sys.argv,weights=str(weight),yolo_sha=sha(weight),quality=90,seed=0)
    out.mkdir(exist_ok=False)
    # Use body and camera angles only. No oracle mask, crop or target coordinate.
    cfg=read(source/'results.json')
    views={'baseline_t'+str(cfg['trigger_t']):cfg['start']}
    views.update({name:r['actual'] for name,r in cfg['branches'].items()})
    sys.path[:]=[str(Path(__file__).resolve().parent),str(weight.parents[1]),*filter(None,paths)]
    import cv2,torch,random
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    scratch=out/'yolo'
    scratch.mkdir()
    (scratch/'yolov7').symlink_to((Path(meta['cwd'])/'yolov7').resolve(),target_is_directory=True)
    os.chdir(scratch)
    from vlfm.vlm import yolov7
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    assert sha(Path(yolov7.__file__))==meta['module_sha256']
    summary.update(yolo_source=meta['module_sha256'],torch=torch.__version__)
    model=yolov7.YOLOv7(str(weight.resolve()))
    net=Engine(out,'v1')
    cache={}
    try:
        summary.update(orientation=net.meta,frames={})
        for name,pose in views.items():
            path=source/(name+'.png')
            rgb=np.asarray(Image.open(path).convert('RGB'))
            digest=sha(path)
            pic=str_to_image(image_to_str(rgb,quality=90))
            det=model.predict(pic).to_json()
            res=[]
            for i,(box,score,tag) in enumerate(zip(det['boxes'],det['logits'],det['phrases'])):
                if tag!='couch':continue
                b=np.rint(np.clip(box,0,1)*[640,480,640,480]).astype(int).tolist()
                x,y,r,h=b
                if r<=x or h<=y:continue
                key=(digest,tuple(b))
                if key not in cache:
                    cache[key]=net.run(f'{name}_{i}',rgb[y:h,x:r].copy())
                p=cache[key]
                value=yaw([p[k] for k in ('azi','ele','roll')],[pose['yaw_deg'],pose['pitch_deg']],b)
                res.append(dict(box=b,score=float(score),yaw=value,v1=p))
            summary['frames'][name]=dict(sha=digest,couch=res)
            print(name,[(r['score'],r['box'],r['yaw']) for r in res],flush=True)
    finally:
        net.close()
    with (out/'predictions.json').open('x') as f:json.dump(summary,f,indent=1,allow_nan=False)

if __name__=='__main__':
    main(*(Path(p).resolve() for p in sys.argv[1:]))
