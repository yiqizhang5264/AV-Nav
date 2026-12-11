"""First-write counterfactuals at all recorded physical branches of strong empty sources.

Each observation pair is a separate alternative. Its parent is the same stay
frame; sibling camera responses are never pooled into a trajectory.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from attested_write import association,project


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric_surface(source,row,observations,arm):
    b=observations["branches"][arm]
    p=source/(observations["scene"]+"_"+str(observations["row_index"]))/(arm+".npz")
    with np.load(p) as z:
        raw=(np.asarray(z["depth"])-.5)/4.5
        mask=z["predicted_mask"]
    yaw=(b["commands"].count(2)-b["commands"].count(3)-observations["prefix"][-1]["right_turns"])*30.
    pose=Rotation.from_quat(row["start_rotation"])*Rotation.from_euler("y",yaw,degrees=True)
    tf=np.eye(4)
    tf[:3,:3]=pose.as_matrix() @ np.array([[0,-1,0],[0,0,1],[-1,0,0]])
    tf[:3,3]=np.asarray(b["body_world"])+[0,.88,0]
    f=320/np.tan(np.deg2rad(79/2))
    return project(raw,mask,tf,.5,5.,f,f)


def truth(g):
    if not g:
        return None
    highest=max(g,key=lambda v:v["mask_iou"])
    if highest["mask_iou"]>=.5:
        return highest["instance"]
    return "wrong" if highest["mask_iou"]==0 else None


def analyze(source, cloud, out, registration=None):
    out.mkdir(parents=True,exist_ok=False)
    table=defaultdict(dict)
    for l in (cloud/"endpoints.jsonl").open():
        v=json.loads(l)
        table[v["row_sha256"]][v["arm"]]=v
    raw=[json.loads(l) for l in (source/"outcomes.jsonl").open()]
    protocol=json.loads((registration or source/"protocol.json").read_text())
    registered=protocol["samples"] if "samples" in protocol else protocol["rows"]
    refs={r["row_sha256"]:r for r in registered}
    outrows=[]
    source_summary=[]
    for obs in raw:
        uid=obs["row_sha256"]
        stay=table[uid].get("stay")
        if not stay or stay["review"]!="yes":
            continue
        seeds_empty=[t["seed"] for t in stay["trials"] if not t["native"]["after_clear"]]
        if not seeds_empty:
            continue
        anchor=metric_surface(source,refs[uid],obs,"stay")
        source_summary.append(dict(uid=uid,scene=obs["scene"],index=obs["row_index"],
            source_truth=truth(stay["top_gt"]),seeds_empty=seeds_empty))
        for arm in obs["branches"]:
            b=obs["branches"][arm]
            if arm=="stay" or not b["achieved"] or not b["detections"] or b["detections"][0]["confidence"]<.8:
                continue
            if arm not in table[uid]:
                raise ValueError("Missing recorded frozen verifier endpoint on reached strong box")
            v=table[uid][arm]
            linked,ab,ba=association(anchor,metric_surface(source,refs[uid],obs,arm))
            same_visual=(b["rgb_sha256"]==obs["branches"]["stay"]["rgb_sha256"] and
                         v["mask_sha"]==stay["mask_sha"])
            verdict=v["review"]
            if same_visual and verdict!=stay["review"]:
                raise ValueError("Fixed verifier for identical inputs differed")
            allowed=same_visual or linked or verdict=="yes"
            if v["outer_offset"]:
                request=False
            else:
                request=not (same_visual or linked)
            before=[t["seed"] for t in v["trials"] if t["seed"] in seeds_empty and
                    t["native"]["after_clear"] and not v["outer_offset"]]
            item=dict(uid=uid,scene=obs["scene"],index=obs["row_index"],category=obs["category"],
                arm=arm,source_truth=truth(stay["top_gt"]),endpoint_truth=truth(v["top_gt"]),
                steps=len(b["commands"]),score=v["score"],verdict=verdict,same_visual=same_visual,
                source_support=ab,current_support=ba,linked=linked,request=request,outer_offset=v["outer_offset"],
                native_write_seeds=before,attested_write_seeds=before if allowed else [])
            outrows.append(item)
    absolute=Counter()
    for x in outrows:
        if x["native_write_seeds"]:
            a=x["endpoint_truth"]
            group="unknown" if a is None else "wrong" if a=="wrong" else "legal"
            absolute["native_"+group]+=1
            if x["attested_write_seeds"]:
                absolute["attested_"+group]+=1
            elif a!="wrong" and a is not None:
                absolute["lost_legal"]+=1
        absolute["requests_per_independent_branch"]+=int(x["request"])
    (out/"measured.json").write_text(json.dumps(dict(episodes=len(raw),
        source_table_sha=sha(source/"outcomes.jsonl"),cloud_table_sha=sha(cloud/"endpoints.jsonl"),
        positive_and_empty_sources=source_summary,reached_strong_nonstay_pairs=len(outrows),
        counts=absolute,pairs=outrows),indent=2,allow_nan=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("source","cloud","out"):
        ap.add_argument(k,type=Path)
    ap.add_argument("--registration", type=Path)
    a=ap.parse_args()
    analyze(a.source,a.cloud,a.out,a.registration)
