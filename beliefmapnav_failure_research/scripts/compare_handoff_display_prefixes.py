"""Measure how much of every fresh passive debug-image prefix matches the archived historical RGB panel."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from build_episode_index import checksum
from probe_semantic_windows import GATES


def panel(path):
    raw=path.read_bytes()
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise ValueError(f"Could not decode {path}")
    height=image.shape[0]
    width=int(640*height/480)
    if width>=image.shape[1]:raise ValueError("RGB panel extent exceeds the composite")
    data=np.ascontiguousarray(image[:,:width])
    # Same historical normalization and mask logic as probe_semantic_windows.archived_panel.
    small=cv2.resize(data,(320,240),interpolation=cv2.INTER_AREA)
    hi,lo=small.max(axis=2).astype(np.int16),small.min(axis=2).astype(np.int16)
    saturated=((hi>=175)&(lo<=75)&(hi-lo>=125)).astype(np.uint8)
    region=~cv2.dilate(saturated,np.ones((5,5),dtype=np.uint8)).astype(bool)
    first_row=int(np.ceil(max(56,np.ceil(.06*height))*240/height))
    return (hashlib.sha256(raw).hexdigest(),hashlib.sha256(data.tobytes()).hexdigest(),
            small[first_row:],region[first_row:])


def audit(directory,original,labeled):
    out=[]
    subdirs=[p for p in (directory/"merge_images").glob("*") if p.is_dir()]
    if len(subdirs)!=1: raise ValueError("Expected one captured episode image directory")
    for t in range(labeled["steps"]):
        name=f"{t}.jpg"
        a,ap,small_a,valid_a=panel(original/name)
        b,bp,small_b,valid_b=panel(subdirs[0]/name)
        valid=valid_a&valid_b
        area=float(valid.mean())
        delta=np.abs(small_a.astype(np.int16)-small_b.astype(np.int16)).mean(axis=2)[valid]
        mae=float(delta.mean()) if delta.size else None
        p95=float(np.percentile(delta,95)) if delta.size else None
        if a==b:category="composite_byte_equal"
        elif ap==bp:category="decoded_full_resolution_panel_equal"
        elif (area>=GATES["min_image_fraction"] and mae is not None and mae<=GATES["max_mae"] and p95<=GATES["max_p95"]):
            category="masked_appearance_within_absolute_thresholds"
        else: category="outside_absolute_thresholds"
        out.append(dict(t=t,history_jpg=a,fresh_jpg=b,comparison=category,used_fraction=area,mae=mae,p95=p95))
    return dict(uid=labeled["uid"],n=len(out),first_different_action=labeled["first_different_action"],
                first_different_mode=labeled["first_different_mode"],counts=dict(Counter(r["comparison"] for r in out)),frames=out,
                meaning="The 640:480 source occupies the first panel. Equal compressed composites or full decoded RGB panels "
                "are direct display equality. Remaining pairs are compared on jointly non-saturated normalized pixels excluding the title. "
                "A small absolute error is descriptive; no wrong-time-frame distinction is asserted by this comparison, and raw policy RGB is unavailable for the historical run.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("capture_report",type=Path)
    p.add_argument("historical_appearance",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    capture=json.loads(a.capture_report.read_text()); history=json.loads(a.historical_appearance.read_text())
    if capture["aligned_historical_report_sha256"]!=checksum(a.historical_appearance):raise ValueError("Mismatched history report")
    row,=[r for r in history["cases"] if r["uid"]==capture["uid"]]
    data=audit(Path(capture["record_directory"]),Path(row["image_dir"]),capture)
    data.update(source_sha256=checksum(a.capture_report),script_sha256=checksum(Path(__file__)))
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write("\n")
    print(data["uid"],data["counts"])

