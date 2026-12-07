"""Read room-colour evidence around drawn frontiers, independently in two scalar panels."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import cv2
import numpy as np

from panel_checks import circles


def red_rings(image):
    blue,green,red=cv2.split(image)
    mask=((red>170)&(green<90)&(blue<90)).astype("float32")
    template=np.zeros((17,17),np.float32)
    cv2.circle(template,(8,8),5,1,3)
    scores=cv2.matchTemplate(mask,template,cv2.TM_CCORR_NORMED)
    local=(scores==cv2.dilate(scores,np.ones((7,7),np.uint8)))&(scores>=.85)
    yy,xx=np.where(local)
    return [(int(x+8),int(y+8)) for x,y in zip(xx,yy)]


def nearby_room(room,xy):
    palette=cv2.applyColorMap(np.linspace(0,255,10,dtype=np.uint8).reshape(-1,1),cv2.COLORMAP_JET).reshape(10,3)
    x,y=xy; xs=np.arange(x-15,x+16,5);ys=np.arange(y-15,y+16,5)
    xx,yy=np.meshgrid(xs,ys)
    valid=((xx-x)**2+(yy-y)**2<=225)&(xx>=0)&(yy>=0)&(xx<1000)&(yy<1000)
    colours=room[yy[valid],xx[valid]].astype(float)
    ds=np.linalg.norm(colours[:,None,:]-palette,axis=2)
    votes=np.bincount(ds[ds.min(axis=1)<=25].argmin(axis=1),minlength=10)
    # A partly observed frontier can have few coloured neighbours. Require support.
    if votes.sum()<3 or votes.max()*2<=votes.sum():return None
    return int(votes.argmax())


def inspect(path):
    frame=cv2.imread(str(path))
    if frame is None or frame.shape[:2]!=(1000,7733):return None
    a,b,room=frame[:,2333:3333],frame[:,3383:4383],frame[:,-1200:-200]
    p,sa=circles(a);q,sb=circles(b)
    selected=nearby_room(room,p) if min(sa,sb)>=.85 and np.linalg.norm(np.subtract(p,q))<=1.5 else None
    others=red_rings(b)
    centers=[c for c in red_rings(a) if any(np.linalg.norm(np.subtract(c,d))<=1.5 for d in others)]
    return dict(selected=selected,other=[nearby_room(room,c) for c in centers],xy=p if min(sa,sb)>=.85 else None)


def main():
    p=argparse.ArgumentParser()
    for k in ["root","names","out"]:p.add_argument(k,type=Path)
    args=p.parse_args();cv2.setNumThreads(1)
    names=json.loads(args.names.read_text())
    # Fourteen room/door hypotheses frozen from original names, plus DYeh:23.
    selected={u for u,r in names.items() if any(k in r['note'].lower() for k in
        ['bathroom','bedroom','living room','客厅','房间类型','门框','门内'])}
    with (args.root/'data/episode_master_index.csv').open() as f:
        index={r['episode_uid']:r for r in csv.DictReader(f)}
    out={}
    with gzip.open(args.root/'diagnostics/module_events_02/timeline.jsonl.gz','rt') as f:
        for ln in f:
            ep=json.loads(ln);uid=ep['episode_uid']
            if uid not in selected:continue
            eligible=[r for r in ep['rows'] if r['mode']=='explore']
            if not eligible:continue
            rows=[eligible[i] for i in np.unique(np.linspace(0,len(eligible)-1,9,dtype=int))]
            out[uid]=[dict(t=r['policy_step'],lf=r['action_line'],panel=inspect(Path(index[uid]['image_dir'])/f"{r['policy_step']}.jpg")) for r in rows]
    with args.out.open('x') as f:json.dump(out,f,indent=1)


if __name__=='__main__':main()
