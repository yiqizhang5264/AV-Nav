"""Single-instance orientation benchmark. Only the image manifest is visible to this program."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps
import torch
import transformers

MODEL = {
    'v1': ('821cadf5cf85b09696c816dd5c0f04481cff661b256c2d95a941905ac4b2ac82',
           '759282c26e924988c952d6d33212c48349dc9aff'),
    'v2': ('7b6b7f258d32b95123b9d023005ecca357d8ab944fb83476f532d3cf7a2295eb',
           '73b11c9dc83e84daeb563d0c766831f2c66b0a18'),
}


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(16<<20), b''):
            h.update(b)
    return h.hexdigest()


def verify(src, name):
    tree=json.loads((src.parent.parent/name/'src.json').read_bytes())
    if tree['sha'] != MODEL[name][1]:
        raise ValueError('Unpinned upstream version')
    for item in tree['tree']:
        if item['path'].endswith('.py') and not item['path'].startswith('render/'):
            raw=(src/item['path']).read_bytes()
            if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()!=item['sha']:
                raise ValueError('source mismatch '+item['path'])


def make_net(root, name):
    src=(root/'thirdparty'/name).resolve()
    verify(src,name)
    sys.path.insert(0,str(src))
    if name=='v1':
        from vision_tower import DINOv2_MLP, FLIP_DINOv2, Dinov2Config
        config=Dinov2Config.from_pretrained(str(src),local_files_only=True)
        # The released task checkpoint contains the whole backbone. Never download a second backbone.
        with patch.object(FLIP_DINOv2,'from_pretrained',side_effect=lambda *a,**k: FLIP_DINOv2(config)):
            net=DINOv2_MLP('large',1024,902,True,False,False)
        processor=transformers.AutoImageProcessor.from_pretrained(str(src),local_files_only=True)

        def infer(square):
            pixels=processor(images=square,do_center_crop=False,size={'shortest_edge':224},return_tensors='pt')['pixel_values']
            assert pixels.shape==(1,3,224,224)
            out=net({'pixel_values':pixels.to('cuda')}).float()
            assert out.shape==(1,902)
            return out,float(out[:,-2:].softmax(-1)[0,0])
    else:
        from vision_tower import VGGT_OriAny_Ref
        sys.modules['rembg']=types.ModuleType('rembg')  # unused optional GUI dependency
        from utils.app_utils import preprocess_images,val_fit_alpha
        net=VGGT_OriAny_Ref(dtype=torch.bfloat16,out_dim=900,nopretrain=True)

        def infer(square):
            inputs=preprocess_images([square],mode='pad').unsqueeze(0).to('cuda')
            assert inputs.shape==(1,1,3,518,518)
            out=net(inputs).view(1,-1)
            assert out.shape==(1,900)
            with contextlib.redirect_stdout(io.StringIO()):
                alpha=val_fit_alpha(torch.sigmoid(out[:,:360]).cpu().float().numpy())
            return out.float(), int(alpha[0])

    checkpoint=root/(name+'.pt')
    if sha(checkpoint)!=MODEL[name][0]:
        raise RuntimeError('unverified weights')
    params=torch.load(checkpoint,map_location='cpu',weights_only=True)
    net.load_state_dict(params,strict=True)
    del params
    net.eval().to('cuda')

    def predict(pic):
        square=ImageOps.pad(pic,(max(pic.size),)*2,color='white')
        tensor,flag=infer(square)
        a=tensor[0].cpu().numpy()
        if not np.isfinite(a).all():
            raise ValueError('nonfinite prediction')
        return dict(azi=int(a[:360].argmax()),ele=int(a[360:540].argmax())-90,roll=int(a[540:900].argmax())-180,
                    flag=flag,defined=(flag>=.5 if name=='v1' else flag!=0)),a[:360].copy()
    return predict,sum(p.numel() for p in net.parameters())


def rgb(folder,key,meta):
    path=folder/'crops'/(key+'.png')
    assert sha(path)==meta['sha']
    with Image.open(path) as im:
        return im.convert('RGB')


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('name',choices=['v1','v2'])
    ap.add_argument('out')
    ap.add_argument('inputs',nargs='+')
    args=ap.parse_args()
    root=args.root.resolve()
    dest=root/args.out
    dest.mkdir(exist_ok=False)
    torch.manual_seed(425)
    np.random.seed(425)
    clock=time.perf_counter
    start=clock()
    rows={}
    sources={}
    for folder in args.inputs:
        path=root/folder/'images.json'
        sources[folder]=sha(path)
        for key,v in json.loads(path.read_bytes()).items():
            assert key not in rows
            rows[key]=(path.parent,v)
    predict,nparams=make_net(root,args.name)
    torch.cuda.synchronize()
    run=dict(model=args.name,commit=subprocess.check_output(['git','-C',str(Path(__file__).parent),'rev-parse','HEAD'],text=True).strip(),
             torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(),gpu_index=os.environ['CUDA_VISIBLE_DEVICES'],seed=425,
             precision='fp32' if args.name=='v1' else 'bf16 autocast',batch=1,weights=MODEL[args.name][0],
             upstream=MODEL[args.name][1],strict=True,setup_seconds=clock()-start,parameters=nparams,input_sha=sources,
             cmd=sys.argv,python=sys.executable,tf32=torch.backends.cuda.matmul.allow_tf32)
    print('WEIGHTS OK',args.name,run['weights'],run['setup_seconds'],flush=True)
    # Same crops for both timed runs. No access to identity, semantic masks or reference angles.
    order=sorted(rows,key=lambda s:hashlib.sha256(s.encode()).digest())
    def image(k):
        d,m=rows[k]
        return rgb(d,k,m)
    sample=[image(k) for k in order[:80]]
    for i in range(12):
        predict(sample[i%len(sample)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timing=[]
    for i in range(80):
        t=clock()
        predict(sample[i%len(sample)])
        torch.cuda.synchronize()
        timing.append((clock()-t)*1000)
    run.update(median_ms=float(np.median(timing)),p95_ms=float(np.percentile(timing,95)),timing=timing,
               peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    raw={}
    with (dest/'predictions.jsonl').open('x') as f:
        for i,(key,(_,meta)) in enumerate(rows.items(),1):
            row,raw[key]=predict(image(key))
            f.write(json.dumps(dict(id=key,sha=meta['sha'],**row),allow_nan=False)+'\n')
            if i%100==0:
                f.flush()
                print(i,len(rows),round(clock()-start,1),flush=True)
    np.savez_compressed(dest/'azimuth_logits.npz',**raw)
    run.update(count=len(rows),elapsed_s=clock()-start,output_sha=sha(dest/'predictions.jsonl'))
    with (dest/'run.json').open('x') as f:
        json.dump(run,f,indent=1)
    print('COMPLETE',run['count'],run['median_ms'],run['p95_ms'],run['peak_GiB'])


if __name__=='__main__':
    main()
