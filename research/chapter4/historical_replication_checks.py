"""Check that the full native survey reproduces the previous 24-action measurement on its exact intersection."""
import argparse
from collections import Counter
import json
from pathlib import Path


def read(p):return json.loads(p.read_bytes())


def run(a):
    full=read(a.full/"protocol.json")
    early={}
    for d in a.early:
        for row in map(json.loads,(d/"rows.jsonl").read_bytes().splitlines()):early[row["uid"]]=row
    if set(early)!=set(full["uids"]):raise ValueError("Early and full scene cohorts differ")
    rows=[];totals=Counter()
    for uid in full["uids"]:
        row=read(a.full/uid.replace(":","_")/"trajectory.json");prev=early[uid];counts=Counter();issues=[]
        status=prev["status"];cue=prev.get("cue_t");obs=row.get("observations",{})
        if cue is not None:
            t=obs.get(str(cue),{})
            if "detections" in t:counts["source_all_box_mask_metrics_identical"]=int(t["detections"]==prev["source_detections"])
            else:issues.append([cue,"source_not_bound_against_full_distractor_set"])
        jpeg={f["t"]:f for f in prev.get("jpeg_binding",[])}
        for old in prev.get("tested",[]):
            t=old["t"];cur=obs.get(str(t),{})
            if cur.get("jpeg_sha")!=jpeg[t]["sha256"]:issues.append([t,"jpeg_sha"]);continue
            counts["previously_tested_frames"]+=1
            if "detections" not in cur:
                counts["now_unbound_with_more_distractors"]+=1;continue
            if len(cur["detections"])!=old["n_target_boxes"]:issues.append([t,"target_box_count"])
            else:counts["same_target_box_count"]+=1
        for old in prev.get("ordinary",[]):
            t=old["t"];cur=obs.get(str(t),{})
            if not old["bound"] or "detections" not in cur:continue
            counts["paired_native_future"]+=1
            if old["detections"]==cur["detections"]:counts["identical_all_future_boxes_and_instance_metrics"]+=1
            else:issues.append([t,"future_box_or_mask_metrics"])
        if status=="no_ordinary_explore" and row.get("status")!="no_ordinary_explore":issues.append([None,"no_explore_disagreement"])
        if counts.get("source_all_box_mask_metrics_identical",1)==0:issues.append([cue,"source_box_or_mask_metrics"])
        totals.update(counts);rows.append(dict(uid=uid,measurements=counts,issues=issues))
    with a.output.open("x") as f:json.dump(dict(n=len(rows),totals=totals,rows=rows),f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("full",type=Path);p.add_argument("output",type=Path);p.add_argument("early",nargs=2,type=Path)
    run(p.parse_args())
