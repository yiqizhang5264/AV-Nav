"""Select ordinary explore decisions from a frozen sample before opening any debug images."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import tarfile

import cv2

from build_episode_index import checksum
from screen_endpoints import STEP
from select_decision_pilot import ordering
from summarize_full_opportunities import keyed, read_csv


def nearest_explore(row):
    start, end = int(row["stdout_start_line"]), int(row["stdout_stats_line"])
    center = int(row["center_step"])
    first,last = int(row["first_window_step"]),int(row["last_window_step"])
    eligible = []
    previous = start-1
    with Path(row["stdout_path"]).open("rb") as f:
        for line, raw in enumerate(itertools.islice(f,start-1,end),start):
            m = STEP.fullmatch(raw.strip())
            if m:
                t = int(m[1])
                if t > last:
                    break
                if t >= first and m[2] == b"explore":
                    eligible.append((t,line,int(m[3]),previous+1))
                previous = line
    return min(eligible,key=lambda e:(abs(e[0]-center),e[0])) if eligible else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("index","pilot","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,default=20261203)
    a = p.parse_args()
    master = keyed(read_csv(a.index))
    rows = read_csv(a.pilot)
    keyed(rows)
    pools = {}
    for row in rows:
        uid = row["episode_uid"]
        src = master[uid]
        if any(src[k] != row[k] for k in ("scene_id","target_category","stdout_path","stdout_start_line","stdout_stats_line")):
            raise ValueError(f"Window identity mismatch for {uid}")
        anchor = nearest_explore(row)
        if anchor:
            pools.setdefault((row["side"],row["anchor_kind"]),[]).append((row,anchor))
    selected = []
    scenes = Counter()
    for side,kind,count in [("failure","first_eligible_decision",2),("success","first_eligible_decision",1),
                            ("failure","first_attainment_of_minimum",2),("success","matched_fraction_of_issued_actions",1)]:
        candidates = list(pools.get((side,kind),[]))
        for _ in range(min(count,len(candidates))):
            pick = min(candidates,key=lambda it:(scenes[it[0]["scene_id"]],
                       ordering(a.seed,side+kind,it[0]["episode_uid"])))
            candidates.remove(pick)
            scenes[pick[0]["scene_id"]] += 1
            selected.append(pick)
    a.out.mkdir(parents=True,exist_ok=False)
    design = dict(seed=a.seed,inputs={str(f):checksum(f) for f in (a.index,a.pilot,Path(__file__))},
                  rule="Nearest logged explore to each anchor within frozen window, earlier tie; "
                       "prioritize less used scene then seeded UID within each group. Selection frozen before opening any JPG.",
                  eligible={"|".join(k):len(v) for k,v in pools.items()},
                  chosen=[dict(uid=x["episode_uid"],step=t,lf=line,action=act) for x,(t,line,act,_) in selected])
    (a.out/"design.json").write_text(json.dumps(design,indent=2)+"\n")
    records=[]
    crops = a.out/"crops"
    crops.mkdir()
    for i,(row,(t,line,act,prev)) in enumerate(selected):
        uid=row["episode_uid"]
        img_path=Path(row["original_image_dir"])/f"{t}.jpg"
        image=cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Unable to decode {img_path}")
        h,w=image.shape[:2]
        rgb_w=int(640*h/480)
        # Four scalar maps each carry a 50-pixel colourbar, room labels a 200-pixel legend.
        full_width = rgb_w + 6*h + 4*50 + 200
        if h != 1000 or w not in (rgb_w+h,full_width):
            raise ValueError(f"Unrecognized panel dimensions {w} x {h}")
        packets={"title":image[:65,max(0,w//2-900):min(w,w//2+900)]}
        if w==full_width:
            packets["score"]=image[:,rgb_w+h:rgb_w+2*h]
            packets["uncertainty"]=image[:,rgb_w+2*h+50:rgb_w+3*h+50]
        files={}
        for k,v in packets.items():
            dest=crops/f"{i}_{k}.png"
            if not cv2.imwrite(str(dest),v):
                raise OSError(f"Failed to write {dest}")
            files[k]=dict(path=str(dest),sha256=checksum(dest))
        with Path(row["stdout_path"]).open("rb") as f:
            segment=[(n,raw.decode(errors="replace").strip()) for n,raw in
                     enumerate(itertools.islice(f,prev-1,line),prev)]
        records.append(dict(number=i,episode_uid=uid,side=row["side"],stratum=row["slot"],step=t,mode="explore",action=act,
                            selected_window_anchor=int(row["center_step"]),stdout=row["stdout_path"],lf=line,
                            stdout_raw=segment[-1][1],decision_lines=segment,original=str(img_path),sha256=checksum(img_path),
                            layout=[w,h],crops=files))
    (a.out/"panels.json").write_text(json.dumps(records,indent=2)+"\n")
    with tarfile.open(a.out/"crops.tar.gz",mode="x:gz") as tar:
        for f in sorted(crops.iterdir()):
            tar.add(f,arcname=f.name)
    print(json.dumps(design["chosen"]))


if __name__=="__main__":
    main()
