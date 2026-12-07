"""Produce four untracked original RGB panels per named episode from the original JPEGs."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser()
    for k in ["episodes","semantic","out"]:p.add_argument(k,type=Path)
    a=p.parse_args();cv2.setNumThreads(1); a.out.mkdir(exist_ok=False)
    data=json.loads(a.episodes.read_text())
    semantic={r["uid"]:r for r in map(json.loads,a.semantic.open())}
    idx={}
    for uid,r in data.items():
        anchors=[(r["min_t"],"minimum evaluation distance")]
        obs=[v for v in semantic[uid]["selected"] if v["historical"] and v["historical"]["target_pixels"]>0]
        if obs:
            h=max(obs,key=lambda v:v["historical"]["target_pixels"])
            anchors.append((h["t"],"certified target pixels"))
        if "stop_test" in r:anchors.append((r["stop_test"]["step"],"first near-counter revocation"))
        if r["event_runs"].get("detected_candidate_print"):anchors.append((r["event_runs"]["detected_candidate_print"][0][0],"first candidate processing"))
        anchors.extend([(r["frames"]//2,"middle"),(0,"initial")])
        chosen={}
        for t,why in anchors:
            if t!=r["frames"]-1 and len(chosen)<3:chosen.setdefault(t,why)
        chosen[r["frames"]-1]="last decision"
        sheet=np.full((596,800,3),246,np.uint8)
        for i,(t,why) in enumerate(sorted(chosen.items())):
            original=cv2.imread(str(Path(r["image"])/f"{t}.jpg"))
            assert original is not None and original.shape[0]==1000
            rgb=cv2.resize(original[:,:1333],(360,270),interpolation=cv2.INTER_AREA)
            x=400*(i%2)+10;y=298*(i//2)
            cv2.putText(sheet,f"t{t} | {why}",(x,y+17),cv2.FONT_HERSHEY_SIMPLEX,.46,(20,20,20),1,cv2.LINE_AA)
            sheet[y+23:y+293,x:x+360]=rgb
        name=uid.replace(":","_")+".jpg"
        assert cv2.imwrite(str(a.out/name),sheet,[cv2.IMWRITE_JPEG_QUALITY,88])
        idx[uid]={"sheet":name,"frames":sorted(chosen),"roles":chosen}
    (a.out/"index.json").write_text(json.dumps(idx,indent=1))


if __name__=="__main__":main()
