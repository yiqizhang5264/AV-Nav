"""Test the three hand-named frontier-competition claims and four map-switch claims."""
import argparse
import csv
from collections import Counter
import gzip
import json
from pathlib import Path
import cv2
import numpy as np


FOCUS = ["p53SfW6mjZe:7","p53SfW6mjZe:11","mv2HUxq3B53:96"]
FLOORS = ["DYehNKdT76V:26","DYehNKdT76V:54","qyAac8rV8Zk:82","qyAac8rV8Zk:90"]


def circles(panel):
    blue,green,red = cv2.split(panel)
    mask=((blue<90)&(green>170)&(red>170)).astype("uint8")
    template=np.zeros((17,17),np.uint8)
    cv2.circle(template,(8,8),5,1,3)
    corr=cv2.matchTemplate(mask.astype("float32"),template.astype("float32"),cv2.TM_CCORR_NORMED)
    _,score,_,point=cv2.minMaxLoc(corr)
    return [point[0]+8,point[1]+8],round(score,4)


def selected(frame_path):
    frame=cv2.imread(str(frame_path))
    if frame is None or frame.shape[:2]!=(1000,7733): return None
    a,sa=circles(frame[:,2333:3333])
    b,sb=circles(frame[:,3383:4383])
    if min(sa,sb)<0.85 or np.linalg.norm(np.subtract(a,b))>1.5: return None
    return [*a,sa,sb]


def oscillations(rows,folder):
    # Preselect a 12-step ordinary exploration window before looking at the images.
    width=12
    candidates=[]
    for start in range(12,len(rows)-width+1):
        w=rows[start:start+width]
        if not all(r["mode"]=="explore" for r in w):continue
        turns=sum({a["action"],b["action"]}=={2,3} for a,b in zip(w,w[1:]))
        candidates.append((turns,-start))
    if not candidates:return None
    turns,neg_start=max(candidates); start=-neg_start
    w=rows[start:start+width]
    markers=[selected(folder/f"{r['policy_step']}.jpg") for r in w]
    edges=[]
    for i,(a,b) in enumerate(zip(markers,markers[1:])):
        if a is not None and b is not None:
            delta=float(np.linalg.norm(np.subtract(a[:2],b[:2]))/20)
            edges.append(dict(t=start+i+1,delta_m=round(delta,3),reversal={w[i]["action"],w[i+1]["action"]}=={2,3}))
    return dict(start=start,actions=[r["action"] for r in w],lf=[w[0]["action_line"],w[-1]["action_line"]],
                reversals=turns,detected=markers,edges=edges)


def changes(rows,folder):
    # Foreground mask in a fixed world-aligned obstacle panel; suppress coloured trajectory.
    last=None; changes=[]
    for t,r in enumerate(rows):
        a=cv2.imread(str(folder/f"{t}.jpg"),cv2.IMREAD_REDUCED_COLOR_2)
        if a is None:raise ValueError(t)
        crop=a[10:490,667:1166]
        sample=crop[::2,::2].astype("int16")
        gray=(sample.max(axis=-1)-sample.min(axis=-1))<16
        mask=gray&(sample.mean(axis=-1)<247)
        if last is not None:
            union=np.count_nonzero(mask|last)
            if union>=100:
                j=float(np.count_nonzero(mask^last)/union)
                changes.append([t,round(j,4),r["mode"],rows[t-1]["mode"],r["action_line"]])
        last=mask
    return sorted(changes,key=lambda item:-item[1])[:5]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("scan",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args(); cv2.setNumThreads(1)
    with (a.root/"data/episode_master_index.csv").open() as f:
        master={r["episode_uid"]:r for r in csv.DictReader(f)}
    matches=json.loads((a.scan/"cohort.json").read_text())["matches"]
    chosen=list(dict.fromkeys(FOCUS+[matches[u]["uid"] for u in FOCUS if u in matches]))
    out={"focus":FOCUS,"oscillation":{},"floor_mask_changes":{},"control":{u:matches[u]["uid"] for u in FOCUS if u in matches}}
    with gzip.open(a.root/"diagnostics/module_events_02/timeline.jsonl.gz","rt") as f:
        for line in f:
            rec=json.loads(line);u=rec["episode_uid"]
            if u not in chosen+FLOORS:continue
            rows=rec["rows"];folder=Path(master[u]["image_dir"])
            if u in chosen:out["oscillation"][u]=oscillations(rows,folder)
            if u in FLOORS:out["floor_mask_changes"][u]=changes(rows,folder)
    with a.out.open("x") as f:json.dump(out,f,indent=1)


if __name__=="__main__":main()
