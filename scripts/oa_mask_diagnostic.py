"""Exploratory foreground ablation, independent of the primary score."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def read(p):
    return json.loads(p.read_bytes())


def prepare(root,research,name):
    from oa_replay import replay
    base=root/'prep_hm_a'
    runs=root.parent
    dest=root/name
    dest.mkdir(exist_ok=False)
    crops=dest/'crops'
    crops.mkdir()
    replay(runs,research,dest/'oracle',semantic_id=561)
    import numpy as np
    from PIL import Image
    import torch
    import cv2
    import probe_action_geometry as geo
    cfg=read(runs/'ch4_full_s42_20261218_a/services/plan.json')['ports']['sam']
    w=Path(cfg['weights'])
    assert geo.checksum(w)==cfg['weight_sha']=='6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f'
    sys.path.insert(0,str(w.parents[1]))
    from vlfm.vlm import sam
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    assert geo.checksum(Path(sam.__file__))==cfg['module_sha']
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    net=sam.MobileSAM(str(w))
    orig=read(base/'images.json')
    events=list(map(json.loads,(runs/'ch4_full_s42_20261218_a/run03/active/events.jsonl').read_bytes().splitlines()))
    obs={v['t']:v for v in events if v['event']=='obs'}
    reviewed={s['t']:s for v in events if v['event']=='review_request' for s in v['views']}
    manifest,labels={},{}
    for key,r in read(base/'labels.json').items():
        if r['group'] not in ['hm','review'] or not r['target_pixels'] or not r['unique']:
            continue
        t=r['t']
        pic=Image.open(dest/'oracle'/('%04d.png'%t)).convert('RGB')
        rgb=np.asarray(pic)
        truth=np.load(dest/'oracle'/('%04d_offline.npy'%t))
        l,u,h,b=r['box']
        clip=np.s_[u:b,l:h]
        assert np.array_equal(rgb[clip],np.asarray(Image.open(base/'crops'/(key+'.png'))))
        assert truth[clip].sum()==r['target_pixels']
        prompt=obs[t]['boxes'][int(key.split('_')[-1])][0] if r['group']=='hm' else reviewed[t]['bbox']
        assert list(map(round,prompt))==[l,u,h,b]
        mask=net.segment_bbox(str_to_image(image_to_str(rgb,quality=90)),prompt)>0
        a=mask[clip]
        y=truth[clip]
        inter=int((a & y).sum())
        info=dict(sam_total=int(mask.sum()),sam_box=int(a.sum()),inter=inter,
                  iou=float(inter/(a|y).sum()),precision=inter/max(1,int(a.sum())),recall=inter/int(y.sum()))
        if t==190:
            print('reconstructed SAM, full count vs stored 18269',info,flush=True)
        for kind,m in [('sam',a),('oracle',y)]:
            k=kind+'_'+key
            p=crops/(k+'.png')
            im=Image.fromarray(np.where(m[:,:,None],rgb[clip],255).astype('uint8'))
            im.save(p)
            manifest[k]=dict(w=im.width,h=im.height,sha=geo.checksum(p))
            labels[k]=dict(**r,**info,variant=kind,orig=key,orig_sha=orig[key]['sha'])
    assert len(manifest)==66
    meta=dict(jpeg=90,sam_weight=cfg['weight_sha'],module=cfg['module_sha'],seed=0,
        script=geo.checksum(Path(__file__)),commit=subprocess.check_output(
           ['git','-C',str(Path(__file__).parent),'rev-parse','HEAD'],text=True).strip())
    for k,v in [('labels',labels),('metadata',meta),('images',manifest)]:
        (dest/(k+'.json')).write_text(json.dumps(v,indent=1,allow_nan=False))
    print('prepared',len(manifest),flush=True)


def score_masks(root,name,out,versions):
    import numpy as np
    from oa_score import score,h
    labels=read(root/name/'labels.json')
    images=read(root/name/'images.json')
    rows={}
    for v in versions:
        data={}
        for group in ['pred_'+v,'masked_'+v]:
            p=root/group
            run=read(p/'run.json')
            assert h(p/'predictions.jsonl')==run['output_sha'] and run['model']==v
            assert run['strict']
            for r in map(json.loads,(p/'predictions.jsonl').read_bytes().splitlines()):
                assert r['id'] not in data
                data[r['id']]=r
        for k,info in labels.items():
            old=info['orig']
            assert data[k]['sha']==images[k]['sha'] and data[old]['sha']==info['orig_sha']
            rec=rows.setdefault(old,{key:info[key] for key in ('group','t','target_pixels','ratio','sam_total','sam_box','inter','iou','precision','recall')})
            pred=rec.setdefault(v,{'box':score(info,data[old])})
            pred[info['variant']]=score(info,data[k])
    report={'items':rows}
    for g in ['hm','review']:
        subset=[r for r in rows.values() if r['group']==g]
        s=report[g]={'n':len(subset),'median_iou':float(np.median([r['iou'] for r in subset]))}
        for v in versions:
            for arm in ['box','sam','oracle']:
                e=[r[v][arm]['err'] for r in subset]
                gains=sum(int(not r[v]['box']['ok'] and r[v][arm]['ok']) for r in subset)
                losses=sum(int(r[v]['box']['ok'] and not r[v][arm]['ok']) for r in subset)
                s[v+'_'+arm]=dict(ok=sum(int(x<=30) for x in e),gains=gains,losses=losses,
                                   above90=sum(int(x>90) for x in e),median=float(np.median(e)))
        print(g,s)
    with (root/out).open('x') as f:
        json.dump(report,f,indent=1,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('name')
    p.add_argument('--research',type=Path)
    p.add_argument('--summary')
    p.add_argument('--models',nargs='+',default=['v1','v2'])
    a=p.parse_args()
    if a.research:
        prepare(a.root.resolve(),a.research.resolve(),a.name)
    else:
        score_masks(a.root.resolve(),a.name,a.summary,a.models)
