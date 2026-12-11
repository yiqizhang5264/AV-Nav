"""Read-only byte census of numbered historical collages; time sampled real JPEGs."""
import argparse
import csv
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("master",type=Path);ap.add_argument("out",type=Path)
    args=ap.parse_args()
    rows=list(csv.DictReader(args.master.open(encoding="utf-8-sig")))
    args.out.mkdir(parents=True,exist_ok=False)
    by_worker=defaultdict(list)
    for row in rows:by_worker[row["worker"]].append(row)
    samples=set()
    for worker,pool in by_worker.items():
        ranked=sorted(pool,key=lambda r:hashlib.sha256(("audit_20261212/"+r["episode_uid"]).encode()).digest())
        samples.update(r["episode_uid"] for r in ranked[:8])
    counts=defaultdict(lambda:dict(episodes=0,frames=0,bytes=0))
    issues=[];timings=[]
    for row in rows:
        src=Path(row["image_dir"])
        try:
            with os.scandir(src) as entries:
                files=sorted((int(e.name[:-4]),e.stat().st_size,e.path) for e in entries
                             if e.name.endswith(".jpg") and e.name[:-4].isdecimal())
        except OSError as exc:
            issues.append([row["episode_uid"],str(exc)]);continue
        n=len(files);counts[row["worker"]]["episodes"]+=1
        counts[row["worker"]]["frames"]+=n;counts[row["worker"]]["bytes"]+=sum(f[1] for f in files)
        if n!=int(row["image_frame_count"]) or not all(i==idx and size>0 for i,(idx,size,_) in enumerate(files)):
            issues.append([row["episode_uid"],"count, continuity or zero-byte mismatch"])
        if row["episode_uid"] not in samples or not files:continue
        for j in sorted(set((0,(n-1)//4,(n-1)//2,3*(n-1)//4,n-1))):
            _,size,name=files[j]
            start=time.perf_counter();blob=Path(name).read_bytes();after_read=time.perf_counter()
            img=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR);after_decode=time.perf_counter()
            height,width=img.shape[:2]
            # Rejoin actual copied crop views. This times composition alone at
            # the original shape. It does not replay GPU voxel reductions.
            sw=width//2
            joined=cv2.hconcat([img[:,:sw],img[:,sw:]])
            after_join=time.perf_counter()
            ok,code=cv2.imencode(".jpg",joined);after_encode=time.perf_counter()
            if not ok:raise RuntimeError("OpenCV re-encode failed")
            # Write this independent sample once to the same research mount;
            # report buffered write latency so it cannot be called fsync time.
            target=args.out/"buffered_write_sample.jpg"
            with target.open("wb") as out:out.write(memoryview(code))
            after_write=time.perf_counter()
            timings.append(dict(worker=row["worker"],episode_uid=row["episode_uid"],frame=j,
                                shape=[height,width],original_bytes=size,reencoded_bytes=len(code),
                                read_s=after_read-start,decode_s=after_decode-after_read,
                                concat_s=after_join-after_decode,encode_s=after_encode-after_join,
                                buffered_write_s=after_write-after_encode))
    def millisecond_summary(key):
        z=np.array([r[key] for r in timings])*1000
        return dict(mean=float(z.mean()),median=float(np.median(z)),p90=float(np.quantile(z,.9)))
    sums={k:sum(c[k] for c in counts.values()) for k in ("episodes","frames","bytes")}
    stats=dict(master_sha256=hashlib.sha256(args.master.read_bytes()).hexdigest(),master_rows=len(rows),
               source_groups=counts,total=sums,issues=issues,real_sample_frames=len(timings),
               real_sample_episodes=len({r["episode_uid"] for r in timings}),
               environment=dict(opencv=cv2.__version__,opencv_threads=cv2.getNumThreads()),
               stage_ms={k:millisecond_summary(k) for k in ("read_s","decode_s","concat_s","encode_s","buffered_write_s")})
    (args.out/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    with (args.out/"timings.jsonl").open("x",encoding="utf8") as f:
        for item in timings:f.write(json.dumps(item)+"\n")
    print(json.dumps(stats["total"]),len(timings),"sampled frames",len(issues),"issues")


if __name__=="__main__":
    main()
