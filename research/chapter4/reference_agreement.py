"""Compare archived actions and camera panels against each finished canonical native refresh."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from source_pair import digest,save
from turn_audit import STEP


def row_key(ident):
    path=Path(ident["shard"])
    if digest(path)!=ident["shard_sha256"]:raise ValueError("Refreshed shard changed")
    with gzip.open(path,"rt") as stream:
        row=json.load(stream)["episodes"][ident["row_index"]]
    compact=json.dumps(row,sort_keys=True,separators=(",",":")).encode()
    if hashlib.sha256(compact).hexdigest()!=ident["episode_sha256"]:
        raise ValueError("Runtime compact episode hash differs")
    return hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()


def historical_actions(row):
    start,end=int(row["stdout_start_line"]),int(row["stdout_stats_line"])
    result=[]
    with Path(row["stdout_path"]).open(errors="replace") as stream:
        for n,line in enumerate(itertools.islice(stream,start-1,end),start):
            m=STEP.search(line)
            if m:
                if len(result)!=int(m[1]):raise ValueError("Broken historical action prefix")
                result.append(dict(t=int(m[1]),action=int(m[3]),mode=m[2].strip(),line=n))
    if len(result)!=int(row["action_print_count"]):raise ValueError("Historical action count differs")
    return result


def rgb_panel(path):
    with Image.open(path) as im:
        if im.height!=1000 or im.width<2333:raise ValueError("Unexpected composite geometry")
        return np.asarray(im.crop((0,0,1333,1000)).convert("RGB").resize((320,240),Image.Resampling.BOX),dtype=np.int16)


def compare(row,attempt,terminal):
    ident=json.loads((attempt/"identity.json").read_text())
    key=row_key(ident)
    if key!=row["dataset_row_sha256"]:
        raise ValueError("Refreshed dataset row does not match original")
    new=list(map(json.loads,(attempt/"prefix.jsonl").read_text().splitlines()))
    old=historical_actions(row)
    first=next((t for t,(a,b) in enumerate(zip(old,new)) if a["action"]!=b["action"]),None)
    last=min(len(old),len(new))-1 if first is None else first
    chosen=sorted({i for i in (0,11,12,last-1,last) if 0<=i<=last})
    images=[]
    for t in chosen:
        a=Path(row["image_dir"])/f"{t}.jpg"
        b=attempt/"merge_images/1"/f"{t}.jpg"
        if not a.is_file() or not b.is_file():
            images.append(dict(t=t,available=False));continue
        delta=np.abs(rgb_panel(a)-rgb_panel(b))
        images.append(dict(t=t,available=True,source_sha=digest(a),new_sha=digest(b),
                           camera_panel_mae=float(delta.mean()),p95=float(np.quantile(delta,.95)),
                           equal_fraction=float((delta==0).mean())))
    prev=json.loads(row["metrics_json"])
    rec=json.loads((attempt/"record.json").read_text()) if terminal else {}
    launch=json.loads((attempt/"launch.json").read_text())
    return dict(uid=row["episode_uid"],final=terminal,row_sha=key,compact_sha=ident["episode_sha256"],
                original_policy_sha=row["policy_sha256"],inferred_policy_sha=row["policy_sha256_inferred"],
                refreshed_policy_sha=launch["policy_sha256"],code=launch["commit"],
                old_steps=len(old),read_fresh_steps=len(new),first_different_action=first,
                terminal_length_diverged_with_equal_shared_actions=terminal and first is None and len(old)!=len(new),
                previous_at_difference=old[first] if first is not None else None,
                fresh_at_difference=new[first] if first is not None else None,panels=images,
                original_success=prev["success"],original_spl=prev["spl"],
                fresh_success=rec.get("success"),fresh_spl=rec.get("spl"),fresh_path_m=rec.get("path_length_m"),
                notes="JPEG panels include annotations. Equality of downsampled panels does not prove raw sensor identity.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("master",type=Path)
    ap.add_argument("refresh",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--first-prefix",action="store_true")
    args=ap.parse_args()
    with args.master.open(encoding="utf-8-sig",newline="") as source:
        master={r["dataset_row_sha256"]:r for r in csv.DictReader(source)}
    args.out.mkdir(parents=True,exist_ok=True)
    cases=json.loads((args.refresh/"plan.json").read_text())["selection_rows"]
    for c in cases[:1] if args.first_prefix else cases:
        p=args.refresh/f'row_{c["offset"]:04d}'
        dest=args.out/f'row_{c["offset"]:04d}.json'
        if dest.exists():continue
        while True:
            key="prefix.jsonl" if args.first_prefix else "record.json"
            record=list(p.glob(f"*/attempt_*/{key}"))
            if record:break
            time.sleep(20)
        if len(record)!=1:raise ValueError("Expected one matching attempt")
        attempt=record[0].parent
        ident=json.loads((attempt/"identity.json").read_text())
        v=compare(master[row_key(ident)],attempt,not args.first_prefix)
        save(dest,v)
        print(v["uid"],v["first_different_action"],v["old_steps"],v["read_fresh_steps"],flush=True)
