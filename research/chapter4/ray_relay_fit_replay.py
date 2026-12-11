"""Score fit inputs on previously executed identical commands with rigorous support bounds."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter
from voxel_context_source import digest,put
from ray_relay import select


def bounds(mask_shape,legal_scene_pixels,iou):
    # |M ∩ L| = IoU*(|M|+|L|)/(1+IoU). Rounding reconstructs the integer count.
    return int(round(iou*(mask_shape+legal_scene_pixels)/(1+iou)))


def measured_interval(nmask,intersection,measured):
    return max(0,measured-(nmask-intersection)),min(measured,intersection)


def main(a):
    reg=json.loads((a.fit/"fit_geometry.json").read_text());seal=json.loads((a.fit/"seal.json").read_text())
    assert digest((a.fit/"fit_geometry.json").read_bytes())==seal["fit_geometry_sha"]
    old={e["row_sha256"]:e for e in (json.loads(s) for s in (a.src/"outcomes.jsonl").read_text().splitlines())}
    assert len(old)==len(reg)==288
    rows=[];stats={}
    for r in reg:
        if r["status"]!="weak":continue
        ep=old[r["row_sha256"]];uid=r["row_sha256"]
        anchor=ep["branches"]["stay"]["detections"][0]
        gt=anchor["gt"];src_pos=[g["instance"] for g in gt if g["mask_iou"]>=.5]
        assert len(src_pos)<=1
        group="legal" if src_pos else "partial" if max((g["mask_iou"] for g in gt),default=0)>0 else "zero"
        cmds={"stay":[],"forward":[1],"straight4":[1]*4}
        for mode in ("censored","point"):
            cmds[mode]=r["model"]["plans"][select(r["model"],seal["price"],mode)]
        record=dict(uid=uid,scene=ep["scene"],group=group,actions={})
        for mode,commands in cmds.items():
            matches=sorted((k for k,v in ep["branches"].items() if v["commands"]==commands),key=lambda k:(k!="stay",len(k),k))
            out=dict(commands=commands,n_commands=len(commands),matched=False)
            record["actions"][mode]=out
            if not matches:continue
            k=matches[0];v=ep["branches"][k];dets=v["detections"]
            out.update(matched=True,archive=k,reached=v["achieved"],travel_m=sum(m["moved_m"] for m in v["motions"]),
                       success_lower=False,success_upper=False,false_strong=False,top_score=None)
            if not v["achieved"] or not dets:continue
            data=np.load(a.src/(ep["scene"]+"_"+str(ep["row_index"]))/(k+".npz"))
            mask=data["predicted_mask"];n=int(mask.sum())
            inner=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
            raw=data["depth"];good=inner&(raw>.5)&(raw<=4.75)
            d=dets[0];out["top_score"]=d["confidence"]
            count=int(good.sum());cut=max(100,int(np.ceil(inner.sum()*.5)))
            same=[q for q in d["gt"] if src_pos and q["instance"]==src_pos[0] and q["mask_iou"]>=.5]
            if same:
                g=same[0]
                intersection=bounds(n,g["pixels"],g["mask_iou"])
                least,most=measured_interval(n,intersection,count)
                out.update(support_lower=least,support_upper=most,required=cut,success_lower=least>=cut,success_upper=most>=cut)
            if group=="zero":
                out["false_strong"]=(d["confidence"]>=.8 and count>=cut and max((q["mask_iou"] for q in d["gt"]),default=0)==0)
        rows.append(record)
    for key in ["stay","forward","straight4","point","censored"]:
        counter=Counter()
        for r in rows:
            x=r["actions"][key]
            counter[r["group"]]+=1;counter["commands"]+=x["n_commands"]
            if not x["matched"]:
                counter["unrun"]+=1;counter["unrun_"+r["group"]]+=1
                continue
            counter["matched"]+=1;counter["reached"]+=x["reached"];counter["guaranteed"]+=x["success_lower"]
            counter["possible"]+=x["success_upper"];counter["false_strong_on_confirmed_negative"]+=x["false_strong"]
        stats[key]=counter
    a.out.mkdir(exist_ok=False,parents=True)
    put(a.out/"rows.json",rows);put(a.out/"summary.json",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ["fit","src","out"]:p.add_argument("--"+n,type=Path,required=True)
    main(p.parse_args())
