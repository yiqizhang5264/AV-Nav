"""Verify observed header differences, unchanged RGB and independently read goal-ring locations in the two frozen pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np


COMPARISONS = {
    "83": (("A0","A1"),33,{31:((0,5.3354),(.25,3.3396)),32:((0,5.3354),(-.65,5.325)),
                           33:((.05,5.325),(.25,3.35))}),
    "56": (("A0","L"),13,{12:((-.61768,.76768),(-.61768,.76768)),13:((-.61768,.76768),(1.628,-1.628))}),
}


def actions(path):
    result={}
    for lf,line in enumerate(path.open(encoding="utf-8",errors="replace"),1):
        m=re.fullmatch(r"Step: (\d+) \| Mode: ([\w-]+) \| Action: (\d+)",line.strip())
        if m:
            result[int(m[1])]=dict(mode=m[2],action=int(m[3]),lf=lf)
    return result


def ring(image,coord):
    cx,cy=(int(500-20*coord[1]),int(500-20*coord[0]))
    tile=image[cy-7:cy+8,2333+cx-7:2333+cx+8].astype(np.int16)
    b,g,r=cv2.split(tile)
    y,x=np.indices((15,15))
    d2=(x-7)**2+(y-7)**2
    annulus=(d2>=9)&(d2<=47)
    red=(r>165)&(r>g+75)&(r>b+75)
    yellow=(r>160)&(g>145)&(b<115)&(np.abs(r-g)<70)
    return dict(center_xy=[cx,cy],red=int(np.sum(red&annulus)),yellow=int(np.sum(yellow&annulus)))


def read_pair(base,ep,arms,end,manual):
    dirs=[base/f"ep{ep}_{arm}" for arm in arms]
    stdout=[actions(d/"stdout.log") for d in dirs]
    rows=[]
    for t in range(end+1):
        paths=[d/"merge_images/1"/f"{t}.jpg" for d in dirs]
        images=[cv2.imread(str(f)) for f in paths]
        if any(im is None for im in images):
            raise ValueError(f"Missing image in {paths}")
        a,b=images
        h,w=a.shape[:2]
        if a.shape!=b.shape or h!=1000 or w not in (2333,7733):
            raise ValueError(f"Unexpected panel layout {paths}")
        headers=[np.max(im[:62,w//2-800:w//2+800],axis=2)<30 for im in images]
        row=dict(t=t,actions=[x[t] for x in stdout],paths=[str(p) for p in paths],
                 sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                 header_threshold_unequal=int(np.sum(headers[0]!=headers[1])),
                 rgb_interior_unequal=int(np.sum(np.any(a[:,:1328]!=b[:,:1328],axis=2))),
                 obstacle_interior_unequal=int(np.sum(np.any(a[72:,1344:2320]!=b[72:,1344:2320],axis=2))))
        if w==7733:
            score_delta=cv2.absdiff(a[70:,2344:3320],b[70:,2344:3320])
            row["score_interior_max_channel_diff_above_10"]=int(np.sum(np.max(score_delta,axis=2)>10))
        if t in manual:
            row["header_xy_manual"]=manual[t]
            row["rings_at_manual_coordinates"]=[[ring(im,c) for c in manual[t]] for im in images]
        rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    result={ep:dict(arms=arms,rows=read_pair(a.paired,ep,arms,end,man))
            for ep,(arms,end,man) in COMPARISONS.items()}
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
