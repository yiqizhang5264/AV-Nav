"""Does a nominal bearing correction improve the detection of a clipped candidate?
Only RGB and the original predicted SAM surface are used for association.
"""
from pathlib import Path
import json,hashlib,sys,os,subprocess,argparse,random,tempfile


def load(p):
    return json.loads(p.read_bytes())


def save(p,d):
    with p.open('x') as f:
        json.dump(d,f,allow_nan=False,indent=1,default=lambda obj:obj.tolist())


def main():
    p=argparse.ArgumentParser()
    for k in ('root','audit','out'):
        p.add_argument(k,type=Path)
    opt=p.parse_args()
    out=opt.out.resolve()
    out.mkdir(exist_ok=False)
    assert len(load(opt.audit/'roster.json'))==92
    w=opt.root/'experiments/aa_wave1_20261203_01'
    meta=load(w/'services/yolov7.json')
    weight=Path(meta['weight'])
    samweight=Path(load(w/'services/sam.json')['weight'])
    paths=load(w/'arms/ep83_A0/historical_runtime.json')['paths']
    sys.path[:]=[str(Path(__file__).resolve().parent),str(opt.root/'checkout/beliefmapnav_failure_research/scripts'),
                 str(weight.parents[1]),*filter(None,paths)]
    import cv2,numpy as np,torch
    import probe_action_geometry as geo
    from ch4_transfer_view import warped_support
    from ch4_batch_scan import usable_pixel_box
    from ch4_edge_signals import box_edges
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    tmp=tempfile.TemporaryDirectory(dir=out)
    (Path(tmp.name)/'yolov7').symlink_to((Path(meta['cwd'])/'yolov7').resolve(),target_is_directory=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    os.chdir(tmp.name)
    from vlfm.vlm import yolov7,sam
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    assert geo.checksum(weight)=='b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb'
    assert geo.checksum(samweight)=='6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f'
    assert geo.checksum(Path(yolov7.__file__))==meta['module_sha256']
    assert geo.checksum(Path(sam.__file__))==load(w/'services/sam.json')['module_sha256']
    assert Path(str(weight.resolve()).lower()).samefile(weight)
    yolo=yolov7.YOLOv7(str(weight.resolve()))
    seg=sam.MobileSAM(str(samweight))
    save(out/'meta.json',dict(commit=commit,cmd=sys.argv,seed=0,quality=90,min_coverage=.5,
         torch=torch.__version__,gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),card=torch.cuda.get_device_name(),
         versions={str(k):geo.checksum(k) for k in [weight,samweight,Path(yolov7.__file__),Path(sam.__file__),Path(__file__)]}))

    def predict(path,target,expected):
        rgb=cv2.imread(str(path))[:,:,::-1].copy()
        assert hashlib.sha256(rgb.tobytes()).hexdigest()==expected
        pic=str_to_image(image_to_str(rgb,quality=90))
        raw=yolo.predict(pic).to_json()
        found=[]
        for b,s,tag in zip(raw['boxes'],raw['logits'],raw['phrases']):
            box=np.rint(np.array(b)*[640,480,640,480]).tolist()
            if tag==target and usable_pixel_box(box):found.append((float(s),box))
        return pic,found

    for file in sorted(opt.audit.glob('*/event.json')):
        r=load(file)
        actions=r['online']['actions']
        if not actions:continue
        base=Path(r['source'])
        inp=load(base/'input.json')
        d=out/file.parent.name
        d.mkdir()
        before,pred=predict(file.parent/'before.png',inp['target'],inp['rgb_sha256'])
        assert (inp['score'],inp['box_xyxy']) in pred,(r['uid'],pred)
        mask=cv2.imread(str(base/'perception/mask.png'),0)>0
        assert geo.checksum(base/'perception/mask.png')==inp['mask_sha256']
        old_rgb_mask=seg.segment_bbox(before,inp['box_xyxy'])>0
        assert np.array_equal(mask,old_rgb_mask),r['uid']
        proj=warped_support(mask,actions)
        planned=next(trial for trial in r['probes'] if trial['planned'])
        assert planned['actions']==actions
        pic,found=predict(file.parent/'after.png',inp['target'],planned['rgb_sha256'])
        items=[]
        for score,box in found:
            now=seg.segment_bbox(pic,box)>0
            shared=int((proj & now).sum())
            items.append(dict(score=score,box=box,edges=box_edges(box),area=int(now.sum()),shared=shared,
                        overlap=shared/max(1,int(proj.sum())),iou=shared/max(1,int((proj|now).sum()))))
        best=max(items,key=lambda x:(x['overlap'],x['iou']),default=None)
        ok=bool(best and best['overlap']>=.5 and best['shared']>=24)
        data=dict(uid=r['uid'],step=r['t'],group=r['group'],input_sha=geo.checksum(file),
                  projected=int(proj.sum()),target=inp['target'],first_score=inp['score'],first_box=inp['box_xyxy'],
                  before_verified=True,actions=actions,found=items,best=best,associated=ok)
        save(d/'detection.json',data)
        print(file.parent.name,r['uid'],r['t'],len(items),ok,flush=True)
    os.chdir(out)
    tmp.cleanup()


if __name__=='__main__':
    main()
