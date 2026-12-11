"""Decode native Hershey-rendered coordinates and test them against pre-existing blinded human transcriptions."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np


FONT=cv2.FONT_HERSHEY_SIMPLEX
HEIGHT=60
BASELINE=cv2.getTextSize('target object',FONT,1,2)[0][1]+20
TOKENS='0123456789.-+e'
SPACE=cv2.getTextSize(' ',FONT,1,2)[0][0]-2


@lru_cache(maxsize=32)
def template(s):
    mask=np.zeros((HEIGHT,800),np.uint8)
    cv2.putText(mask,s,(10,BASELINE),FONT,1,255,2)
    cols=np.where(mask.any(axis=0))[0]
    return mask[:,cols[0]:cols[-1]+1],int(cols[0])-10,cv2.getTextSize(s,FONT,1,2)[0][0]-2


def anchor(region,s):
    templ=template(s)[0]
    values=cv2.matchTemplate(region,templ,cv2.TM_CCORR_NORMED).ravel()
    j=int(values.argmax()); best=float(values[j])
    values[max(j-6,0):j+7]=-1
    if best<.78 or best-float(values.max())<.09:return None
    return j,j+templ.shape[1]


def read_title(image):
    if image.shape!=(1000,7733,3):return dict(status='layout')
    region=(image[:HEIGHT,3000:4700].max(axis=2)<65).astype(np.uint8)*255
    left=anchor(region,'last_goal: [');right=anchor(region,'], mode:')
    if not left or not right or right[0]<=left[1]:return dict(status='anchors')
    area=region[:,left[1]:right[0]]
    occupied=np.any(area,axis=0)
    groups=np.flatnonzero(np.diff(np.r_[False,occupied,False])).reshape(-1,2)
    chars=[];prev=None
    for start,end in groups:
        block=area[:,start:end].astype(bool)
        options=[]
        for char in TOKENS:
            raw,offset,advance=template(char)
            if raw.shape!=block.shape:continue
            glyph=raw.astype(bool);iou=np.logical_and(glyph,block).sum()/np.logical_or(glyph,block).sum()
            options.append((float(iou),char,offset,advance))
        options.sort(reverse=True)
        if not options or options[0][0]<.92 or (len(options)>1 and options[0][0]-options[1][0]<.03):
            return dict(status='ambiguous_glyph')
        _,char,offset,advance=options[0]
        origin=int(start)-offset
        if prev is not None:
            space=round((origin-prev)/SPACE)
            if space<0 or abs(origin-prev-space*SPACE)>1:return dict(status='spacing')
            if space:chars.append(' ')
        chars.append(char)
        prev=origin+advance
    tokens=''.join(chars).split()
    if len(tokens)!=2 or any(re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?',s) is None for s in tokens):
        return dict(status='format')
    return dict(status='numeric',xy=list(map(float,tokens)))


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(folders,out):
    results=[]
    for folder in folders:
        cohort=json.loads((folder/'blind_key.json').read_bytes())
        ref=json.loads((folder/'transcription.json').read_bytes())['xy']
        for record,(x,y) in zip(cohort,ref):
            p=Path(record['source'])
            if sha(p)!=record['sha256']:raise ValueError('Original frame changed')
            r=read_title(cv2.imread(str(p)))
            results.append(dict(uid=record['uid'],t=record['t'],source_sha=record['sha256'],source=str(p),
                                manual=[x,y],readout=r,equal=r.get('xy')==[x,y]))
    counts=Counter(r['readout']['status'] for r in results)
    correct=sum(r['equal'] for r in results)
    proof=dict(registered_script=sha(Path(__file__)),counts=dict(counts),exact=correct,controls=len(results),
               pass_for_new_frames=correct>=24 and correct==counts['numeric'],rows=results)
    with out.open('x') as f:json.dump(proof,f,indent=2)
    return proof


def measure(archive,manifest,decoder,control,out):
    test=json.loads(control.read_bytes())
    if not test['pass_for_new_frames'] or test['registered_script']!=sha(Path(__file__)):raise ValueError('Human controls failed')
    sys.path.insert(0,str(decoder));from frontier_pose_pair import decode,nearby
    w={v['uid']:v['steps'] for v in [json.loads(l) for l in (archive/'windows.jsonl').read_bytes().splitlines()]}
    entries=json.loads(manifest.read_bytes())['entries']; records=[]
    for e in entries:
        source=Path(e['image_dir']); counts=Counter();near=[]
        for r in w[e['uid']]:
            p=source/f"{r['policy_step']}.jpg"
            if sha(p)!=r['sha']:raise ValueError('Historical frame changed')
            im=cv2.imread(str(p));title=read_title(im);counts[title['status']]+=1
            if title['status']!='numeric':continue
            x,y=title['xy'];uv=[int(500-20*y),int(500-20*x)]
            ring=r.get('ring');valid=bool(ring and ring['verified'])
            if valid:
                counts['ring_comparable']+=1
                if math.dist(uv,ring['center'])>2.01:
                    counts['ring_disagreement']+=1
                    continue
            if not r['body']:continue
            dx=math.dist(uv,r['body']['uv'])/20
            if dx>.57+1e-9:continue
            yaw=decode(im[:,4433:5433],nearby(*uv,1),'frontier')
            if yaw is None or not yaw['verified']:
                counts['near_missing_candidate_glyph']+=1;continue
            near.append(dict(t=r['policy_step'],action=r['action'],distance_m=dx,xy=[x,y],uv=uv,
                             current_best_yaw=yaw['degrees'],body=r['body'],ring_independently_visible=valid,
                             error_deg=abs((yaw['degrees']-r['body']['yaw']+180)%360-180),jpeg_sha=r['sha']))
        records.append(dict(uid=e['uid'],ordinary=len(w[e['uid']]),counts=dict(counts),near=near))
    with out.open('x') as f:json.dump(dict(control_sha=sha(control),manifest_sha=sha(manifest),script=sha(Path(__file__)),episodes=records),f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='mode',required=True)
    q=sp.add_parser('validate');q.add_argument('out',type=Path);q.add_argument('folders',type=Path,nargs='+')
    q=sp.add_parser('measure')
    for n in ['archive','manifest','decoder','control','out']:q.add_argument(n,type=Path)
    a=p.parse_args();cv2.setNumThreads(1)
    if a.mode=='validate':validate(a.folders,a.out)
    else:measure(a.archive,a.manifest,a.decoder,a.control,a.out)
