"""Measure historical within-episode frame-completion intervals, without touching the output."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("master",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    rows=list(csv.DictReader(a.master.open(encoding="utf-8-sig")))
    gaps=defaultdict(list)
    for r in rows:
        with os.scandir(r["image_dir"]) as entries:
            stamps=sorted((int(e.name[:-4]),e.stat().st_mtime_ns) for e in entries
                          if e.name.endswith(".jpg") and e.name[:-4].isdecimal())
        if len(stamps)!=int(r["image_frame_count"]) or any(t!=i for i,(t,_) in enumerate(stamps)):
            raise ValueError("Image index mismatch "+r["episode_uid"])
        g=np.diff([t for _,t in stamps])*1e-9
        gaps[r["worker"]].extend(g.tolist())
    def stats(items):
        v=np.asarray(items);positive=v[v>0]
        return dict(n=len(v),seconds_raw=float(v.sum()),n_nonpositive=int((v<=0).sum()),
                    p10_median_p90_s=np.percentile(positive,[10,50,90]).tolist(),
                    max_s=float(v.max()),n_above_minute=int((v>60).sum()),
                    hours_above_minute=float(v[v>60].sum()/3600),hours_within_episode=float(v.sum()/3600))
    out=dict(master_sha256=hashlib.sha256(a.master.read_bytes()).hexdigest(),n_episodes=len(rows),
             all=stats([v for x in gaps.values() for v in x]),worker={k:stats(v) for k,v in gaps.items()})
    with a.out.open("x",encoding="utf8") as f:json.dump(out,f,indent=2)
    print(out["all"])


if __name__=="__main__":main()
