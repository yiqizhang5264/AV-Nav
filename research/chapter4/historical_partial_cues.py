"""Follow a high-purity partial legal mask even if its overlap with the whole visible instance is below .5."""
import argparse
from collections import Counter
import json
from pathlib import Path


def read(p):return json.loads(p.read_bytes())


def episode(row):
    obs=row.get("observations",{});ordinary=row["explore"]
    earliest_strict={};anchors=[]
    for t in ordinary:
        fr=obs.get(str(t),{});top=fr.get("detections",[])
        if not top:continue
        b=top[0];item=max(b["legal"],key=lambda z:z["purity"],default=None)
        if item is None:continue
        sid=item["instance"]
        if item["mask_iou"]>=.5:
            earliest_strict.setdefault(sid,t);continue
        if item["purity"]<=.5:continue
        windows={}
        for h in (1,3,6):
            future=[obs.get(str(j),{}) for j in range(t+1,min(t+1+h,len(row["actions"])))]
            seq=[(i,z["detections"]) for i,z in enumerate(future,1) if "detections" in z]
            high=[];strict=[];pure=[]
            for i,bb in seq:
                for bx in bb:
                    agreement=next(z for z in bx["legal"] if z["instance"]==sid)
                    if agreement["purity"]>.5:pure.append(i)
                    if agreement["mask_iou"]>=.5:
                        strict.append(i)
                        if bx["confidence"]>=.8:high.append(i)
            windows[h]=dict(complete=len(seq)==h,first_repeated_pure=min(pure,default=None),
                            first_strict=min(strict,default=None),first_high_strict=min(high,default=None))
        anchors.append(dict(t=t,sid=sid,score=b["confidence"],purity=item["purity"],iou=item["mask_iou"],
                            relative_coverage=item["intersection"]/item["pixels"],mask_area=b["mask_pixels"],visible_area=item["pixels"],windows=windows))
    for a in anchors:a["first_strict_in_ordinary"]=earliest_strict.get(a["sid"])
    return dict(uid=row["uid"],category=row["category"],anchors=anchors)


def group(rows):
    out={};counts=Counter()
    for r in rows:
        aa=r["anchors"];counts["episodes_with_partial"]+=bool(aa);counts["partial_frames"]+=len(aa)
        counts["distinct_episode_instances"]+=len({z["sid"] for z in aa})
        counts["partial_frames_low_score"]+=sum(z["score"]<.8 for z in aa)
        counts["partial_frames_high_score"]+=sum(z["score"]>=.8 for z in aa)
    for name in ("all","first_per_episode_instance","first_before_strict"):
        subset=[]
        for r in rows:
            used=set()
            for z in r["anchors"]:
                new=z["sid"] not in used;used.add(z["sid"])
                if name!="all" and not new:continue
                first=z["first_strict_in_ordinary"]
                if name=="first_before_strict" and first is not None and first<z["t"]:continue
                subset.append(z)
        sub={}
        for h in (1,3,6):
            s=[z["windows"][h] for z in subset]
            sc=Counter(n=len(s))
            for w in s:
                sc["complete"]+=w["complete"]
                for k in ["first_repeated_pure","first_strict","first_high_strict"]:
                    sc[k]+=w[k] is not None
            sub[h]=sc
        out[name]=sub
    return dict(counts=counts,recurrence=out)


def main(a):
    p=read(a.run/"protocol.json");rows=[episode(read(a.run/uid.replace(":","_")/"trajectory.json")) for uid in p["uids"]]
    with a.output.open("x") as f:json.dump(dict(all20=group(rows),independent19=group([r for r in rows if r["uid"]!="TEEsavR23oF:0"]),rows=rows,
        rule="Top deployed target class box each ordinary camera. Its SAM mask has >50% pixels belonging to one validated legal instance, while IoU with all visible pixels in that frame is <.50. Future stricter events use any target-class box at real next steps. Recurrent pure partial cues count high and low confidence. Small visible object area is separate from a fragmented mask."),f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path);p.add_argument("output",type=Path);main(p.parse_args())
