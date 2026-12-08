"""Find historical map markers near the later alternative target, using both score panels."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from build_episode_index import checksum


CASES={"p53SfW6mjZe:91":(317,(415,632)), "p53SfW6mjZe:50":(386,(345,615))}
RADIUS=10  # 0.5 m on this original map. Also publish the raw per-step center.
TEMPLATE=np.zeros((17,17),np.float32)
cv2.circle(TEMPLATE,(8,8),5,1,3)


def rings(panel, around, selected):
    x,y=around
    span=RADIUS+8
    px=panel[y-span:y+span+1,x-span:x+span+1]
    blue,green,red=cv2.split(px)
    mask=((blue<90)&(red>170)&((green>170) if selected else (green<90))).astype("float32")
    scores=cv2.matchTemplate(mask,TEMPLATE,cv2.TM_CCORR_NORMED)
    yy,xx=np.where((scores>=.85)&(scores==cv2.dilate(scores,np.ones((5,5),np.uint8))))
    return [(int(x+i-RADIUS),int(y+j-RADIUS),float(scores[j,i])) for j,i in zip(yy,xx)
            if (i-RADIUS)**2+(j-RADIUS)**2<=RADIUS**2]


def observations(image, around, nearby):
    if image is None:
        raise ValueError("missing historical frame")
    if image.shape[:2]!=(1000,7733):
        return None
    a,b,room=image[:,2333:3333],image[:,3383:4383],image[:,-1200:-200]
    out=[]
    for s in (False,True):
        left,right=rings(a,around,s),rings(b,around,s)
        for x,y,score in left:
            matches=[(xx,yy,s2) for xx,yy,s2 in right if (x-xx)**2+(y-yy)**2<=2.25]
            if len(matches)!=1:
                continue
            out.append(dict(x=x,y=y,status="yellow_chosen" if s else "red_other",
                            panel_scores=[round(score,4), round(matches[0][2],4)],
                            nearby_room=nearby(room,(x,y))))
    return out


def intervals(ts):
    output=[]
    for t in ts:
        if output and t==output[-1][1]+1:
            output[-1][1]=t
        else:
            output.append([t,t])
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();cv2.setNumThreads(1)
    named=a.root/"named_review_20261207/scripts"
    sys.path.insert(0,str(named))
    from room_frontiers import nearby_room
    with (a.root/"data/episode_master_index.csv").open() as f:
        lookup={r["episode_uid"]:r for r in csv.DictReader(f)}
    result={}
    for uid,(gate,center) in CASES.items():
        row=lookup[uid]
        frames={}
        unavailable=[]
        steps=int(row["action_print_count"])
        for t in range(steps):
            path=Path(row["image_dir"])/f"{t}.jpg"
            found=observations(cv2.imread(str(path)),center,nearby_room)
            if found is None: unavailable.append(t)
            if found: frames[t]=found
        if not any(m["status"]=="red_other" and m["nearby_room"]==7 and
                (m["x"]-center[0])**2+(m["y"]-center[1])**2<=2.25 for m in frames.get(gate,[])):
            raise ValueError(f"original marker not recovered at {uid} t{gate}")
        s={}
        for subset,filtered in (("any",set(frames)),("single_unambiguous",{t for t,v in frames.items() if len(v)==1})):
            for name,cond in (("any_marker",lambda m:True),("any_bedroom",lambda m:m["nearby_room"]==7),
                       ("bedroom_other",lambda m:m["nearby_room"]==7 and m["status"]=="red_other"),
                       ("bedroom_chosen",lambda m:m["nearby_room"]==7 and m["status"]=="yellow_chosen"),
                       ("chosen_any_room",lambda m:m["status"]=="yellow_chosen")):
                ts=[t for t,v in frames.items() if t in filtered and any(cond(m) for m in v)]
                s[f"{subset}_{name}"]={"n":len(ts),"n_before_gate":sum(t<gate for t in ts),
                    "first":ts[0] if ts else None, "last":ts[-1] if ts else None, "intervals":intervals(ts)}
        result[uid]={"gate":gate,"center_px":center,"files_examined":steps,"two_panel_frames":steps-len(unavailable),
                     "missing_full_panel_steps":unavailable,
                     "gate_original_sha256":checksum(Path(row["image_dir"])/f"{gate}.jpg"),
                     "historical_image_directory":row["image_dir"],"summary":s,"markers":frames}
    with a.out.open("x") as f:
        json.dump(dict(cases=result,code_sha256=checksum(Path(__file__)),nearby_room_code_sha256=checksum(named/"room_frontiers.py"),
             tolerance_px=RADIUS,scope="Markers near a map coordinate, not persistent doorway, navigability, room identity, or counterfactual success"),f)


if __name__=="__main__":
    main()
