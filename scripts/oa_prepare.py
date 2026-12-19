"""Freeze crops for offline paired orientation tests. Labels live outside the image manifest."""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import subprocess
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, x):
    with p.open('x', encoding='utf8') as f:
        json.dump(x, f, indent=1, allow_nan=False)


def reference(trip, ident):
    from scipy.spatial.transform import Rotation
    origin = np.array(ident['start_position'])
    init = Rotation.from_quat(ident['start_rotation']).as_matrix()
    poses = read(trip/'poses.json')
    clouds = []
    hashes = {'poses.json': sha(trip/'poses.json')}
    for v in poses:
        path = trip/(v['name']+'.npz')
        hashes[path.name] = sha(path)
        with np.load(path, allow_pickle=False) as a:
            label = a['labels'].squeeze()
            depth = a['depth'].squeeze()
        assert label.shape == depth.shape == (480,640)
        y,x = np.where((label == 561) & (depth > .5) & (depth < 5))
        f = 320/math.tan(math.radians(39.5))
        cam = depth[y,x,None]*np.stack([(x-319.5)/f, (239.5-y)/f, -np.ones(len(x))], axis=1)
        r = Rotation.from_quat(np.roll(v['rotation'], -1)).as_matrix()
        local = (cam @ r.T + np.asarray(v['position']) - origin) @ init
        clouds.append(np.c_[-local[:,2], -local[:,0], local[:,1]])
    assert len(clouds) == 3 and min(map(len,clouds)) > 100

    def facing(pts):
        n = np.linalg.eigh(np.cov(pts[:,:2].T))[1][:,0]
        x = pts[:,:2] @ n
        lo, hi = np.percentile(x, [25,75])
        a = float(np.percentile(pts[x <= lo,2],90))
        b = float(np.percentile(pts[x >= hi,2],90))
        if a < b:
            n = -n
        return dict(yaw=math.degrees(math.atan2(n[1], n[0])), low=min(a,b), high=max(a,b))
    all_pts = np.concatenate(clouds)
    return dict(**facing(all_pts), counts=list(map(len,clouds)), files=hashes,
                leave_one_out=[facing(np.concatenate(clouds[:i]+clouds[i+1:]))['yaw'] for i in range(3)],
                voxel5=facing(all_pts[np.unique(np.floor(all_pts/.05),axis=0,return_index=True)[1]])['yaw'])


def add_hm(root, put):
    base = root.parent/'ch4_full_s42_20261218_a'
    log = base/'run03/active/events.jsonl'
    manifest = read(root/'rgb/manifest.json')
    ident = read(base/'run03/identity.json')
    ref = reference(root.parent/'ch4_joint_20261218/trip01',ident)
    events = list(map(json.loads,log.read_bytes().splitlines()))
    obs = {v['t']:v for v in events if v['event']=='obs'}
    assert sha(log) == manifest['events'] and ident['shard_sha256'] == manifest['shard']
    audit = read(base/'sem_run03_1.json')
    assert audit['uid'] == manifest['uid'] == 'p53SfW6mjZe:42'
    assert audit['inputs'][str(log)] == sha(log)
    used = set()
    shots = {v['t']:v for e in events if e['event']=='review_request' for v in e['views']}
    for q in audit['rows']:
        t = q['t']
        frame = Image.open(root/'rgb'/('%04d.png'%t)).convert('RGB')
        a = np.asarray(frame)[None]
        sig = hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
        assert sig == manifest['frames'][str(t)] and q['rgb_exact']
        camera = obs[t]
        boxes = q['raw_boxes']
        assert len(camera['boxes']) == len(boxes)
        gt = next((p for p in q['goal_instances'] if p['sid']==561), None)
        for j,b in enumerate(boxes+([q['review_box']] if t in shots else [])):
            raw = j < len(boxes)
            source = camera['boxes'][j][0] if raw else shots[t]['bbox']
            box = list(map(round,source))
            assert box == b['xyxy']
            key = (sig,tuple(box))
            hit = b['hits'].get('561',0)
            item = dict(t=t,box=box,uid=manifest['uid'],category='sofa',
                        pose=[camera['yaw'],camera['pitch']],rgb=sig,
                        detector_score=camera['boxes'][j][1] if raw else None,
                        target_pixels=hit,ratio=hit/b['n'],truncated=bool(gt and any(gt['edge_pixels_LRTB'])),
                        unique=key not in used if raw else True, sid=561, label=ref['yaw'])
            if raw:
                used.add(key)
            else:
                item['station']=shots[t]['station']
            put('hm' if raw else 'review',f'{t:03d}_{j}',frame.crop(tuple(box)),**item)
    folder = root.parent/'ch4_truncation_20261218'
    for fp in sorted(folder.glob('redetect01/*/detection.json')):
        d = read(fp)
        pair = fp.parent.name
        src = folder/'audit01'/pair
        w = read(src/'event.json')
        seam = w.get('seam') or {}
        if not (seam.get('linked_box') and seam['best_run']>=3 and d['associated']
                and 'boundary' in w['group'] and w['dominant']==w['best_goal'] and w['target']!='plant'):
            continue
        assert d['uid']==w['uid'] and d['actions']==w['online']['actions'] and d['before_verified']
        act = d['actions']
        assert all(x in (2,3,4,5) for x in act)
        pose = [30*(act.count(2)-act.count(3)),30*(act.count(4)-act.count(5))]
        probe, = [p for p in w['probes'] if p['planned']]
        for kind,box,rot,h in [('before',d['first_box'],[0,0],w['source_rgb']),
                               ('after',d['best']['box'],pose,probe['rgb_sha256'])]:
            im=Image.open(src/(kind+'.png')).convert('RGB')
            assert hashlib.sha256(im.tobytes()).hexdigest()==h
            put('rotate',pair+'_'+kind,im.crop(tuple(box)),side=kind,box=box,pose=rot,
                uid=w['uid'],pair=pair,sid=w['dominant'],category=d['target'],rgb=h)
    return dict(geometry=ref,case=manifest,source_sha=sha(base/'sem_run03_1.json'))


def add_external(path, put, sun):
    expected = ('a79fe8038197eb56adec657ece9dfed868755e5114dc6e8f61137658d01a96d0' if sun else
                '53d1ef357ef5538a0c8af94540dda220c97766e2e733b5e75b30e477fb75183d')
    assert sha(path) == expected
    prefix='SUNRGBD_test/' if sun else 'coco_val/'
    meta=prefix+('sunrgbd_meta.csv' if sun else 'coco_anno_direction_ref.csv')
    with tarfile.open(path,'r:gz') as t:
        data=list(csv.DictReader(t.extractfile(meta).read().decode('utf-8-sig').splitlines()))
    chosen={}
    if sun:
        seen=set()
        for category in ['television','toilet','sofa','bed','chair']:
            ordered=sorted((x for x in data if x['category_name']==category),
                           key=lambda x:hashlib.sha256(('OA19/'+x['img_idx']).encode()).digest())
            count=0
            for r in ordered:
                if r['file_path'] in seen:
                    continue
                seen.add(r['file_path'])
                chosen[prefix+'test_crop/'+r['img_idx']+'.jpg']=r
                count+=1
                if count==100:
                    break
            assert count==100,(category,count)
    else:
        classes={'56':'chair','57':'sofa','58':'plant','59':'bed','61':'toilet','62':'television'}
        for r in data:
            if r['class'] in classes:
                chosen[prefix+'class_seg/white/'+r['class']+'/'+r['uid']+'.jpg']=r
        assert len(chosen)==120
    with tarfile.open(path,'r|gz') as t:
        for m in t:
            if m.name not in chosen:
                continue
            r=chosen.pop(m.name)
            im=Image.open(io.BytesIO(t.extractfile(m).read())).convert('RGB')
            if sun:
                uid=r['img_idx']
                info=dict(category=r['category_name'],label=float(r['azi']),angles=[float(r[k]) for k in ['azi','ele','rot']],
                          uid=uid,image_id=r['image_id'])
                w,h=im.size
                assert w>=2
                for cut,pic in [('raw',im),('left',im.crop((0,0,w//2,h))),('right',im.crop((w-w//2,0,w,h)))]:
                    put('sun',uid+'_'+cut,pic,cut=cut,**info)
            else:
                put('coco',r['class']+'_'+r['uid'],im,uid=r['uid'],label=int(r['direction']),category=classes[r['class']])
    assert not chosen, list(chosen)[:3]
    return expected


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('name')
    ap.add_argument('--scope',choices=['hm','sun','coco','all'],default='all')
    a=ap.parse_args()
    root=a.root.resolve()
    dest=root/a.name
    dest.mkdir(exist_ok=False)
    crops=dest/'crops'
    crops.mkdir()
    images={}
    labels={}
    metadata=dict(commit=subprocess.check_output(['git','-C',str(Path(__file__).parent),'rev-parse','HEAD'],text=True).strip())
    def put(group,key,pic,**info):
        k=group+'_'+key
        assert k not in images and min(pic.size)>0
        p=crops/(k+'.png')
        pic.save(p)
        images[k]=dict(w=pic.width,h=pic.height,sha=sha(p))
        labels[k]=dict(group=group,**info)
    if a.scope in ['all','hm']:
        metadata.update(add_hm(root,put))
    for scope,filename in [('coco','ori_COCO.tar.gz'),('sun','SUNRGBD_test.tar.gz')]:
        if a.scope in ['all',scope]:
            metadata[filename]=add_external(root/filename,put,scope=='sun')
    metadata['counts']=dict(collections.Counter(r['group'] for r in labels.values()))
    save(dest/'labels.json',labels)
    save(dest/'metadata.json',metadata)
    save(dest/'images.json',images)
    print(metadata['counts'],metadata.get('geometry',{}))


if __name__=='__main__':
    main()
