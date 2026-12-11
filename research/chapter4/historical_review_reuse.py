"""Locate a first cold native review followed by a later cloud write without a new visual review."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

from historical_handoff_landmarks import MASKS,RETURNS,accepted_writes
from source_pair import ROOT,digest,save


CHOICE={"multiple_detection_comparison","vqa_color_return","selected_detection_index"}
ABORT=CHOICE|RETURNS|{"vqa_reject","goal_invalidation","existing_cloud_with_detection"}
CANONICAL="c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d"


def inspect_native(timeline,meta):
    seq=timeline["rows"]
    q=dict(uid=timeline["episode_uid"],scene=meta["scene_id"],category=meta["target_category"],
           version=meta["policy_sha256"],success=int(json.loads(meta["metrics_json"])["success"]),
           spl=json.loads(meta["metrics_json"])["spl"],source=None,following=None)
    first=None
    for s in seq:
        names=[e["event"] for e in s["events"]]
        if any(n in MASKS for n in names):
            first=s
            break
        if "map_post_true" in names or "existing_cloud_with_detection" in names or s["mode"]=="navigate":
            return dict(q,status="already_had_navigation_evidence")
    if first is None:return dict(q,status="no_logged_mask")
    names=[e["event"] for e in first["events"]]
    a=accepted_writes(first)
    if (len(a)!=1 or a[0]["marker"]!="normal_mask_before_offset_gate" or names.count("normal_mask_before_offset_gate")!=1
            or any(n in CHOICE|{"existing_cloud_with_detection"} for n in names) or names.count("vqa_normal_return")!=1):
        return dict(q,status="first_mask_not_unique_normal_review")
    q["source"]=dict(a[0],t=first["policy_step"],mode=first["mode"],action_line=first["action_line"])
    if a[0]["post"]=="map_post_true":return dict(q,status="immediate_cloud")
    if q["version"]!=CANONICAL:return dict(q,status="different_or_unknown_deployment")
    for st in seq[first["policy_step"]+1:]:
        ev=sorted(st["events"],key=lambda s:s["lf"])
        names=[e["event"] for e in ev]
        if any(n in ABORT for n in names):return dict(q,status="intervening_review_reset_or_cloud")
        if "map_post_true" in names:
            if names.count("normal_mask_before_offset_gate")!=1 or names.count("map_post_true")!=1:
                return dict(q,status="later_ambiguous_mask")
            m=next(e for e in ev if e["event"]=="normal_mask_before_offset_gate")
            v=next(e for e in ev if e["event"]=="map_post_true")
            if m["lf"]>=v["lf"]:return dict(q,status="unbound_later_write")
            q["following"]=dict(t=st["policy_step"],mask_lf=m["lf"],post_lf=v["lf"],
                action_line=st["action_line"],mode=st["mode"],gap=st["policy_step"]-first["policy_step"])
            return dict(q,status="later_unreviewed_cloud")
        if st["mode"]=="navigate":return dict(q,status="intervening_navigation")
    return dict(q,status="no_later_write_before_terminal")


def run(out):
    master=ROOT/"data/episode_master_index.csv"
    timeline=ROOT/"diagnostics/module_events_02/timeline.jsonl.gz"
    with master.open(encoding="utf-8-sig",newline="") as f:meta={r["episode_uid"]:r for r in csv.DictReader(f)}
    out.mkdir(exist_ok=False,parents=True)
    save(out/"design.json",dict(code=digest(Path(__file__)),master=digest(master),timeline=digest(timeline),
         definition="First ever normal processed mask, unique returned normal review at that time, no prior positive cloud or navigate, no previous mask, one normal mask only. Initial empty/absent post; later one normal mask and true cloud print, no intervening VQA/choice/reset/observed existing cloud or navigation. Canonical source only for consecutive-event inference. Silent edge and explicit empty kept separate.",
         sample="For each scene, up to two registered later-unreviewed pairs, first by smallest SHA in each of two time gaps (<=6 and >6 actions), fill with remaining by fixed hash. No use of object identity or outcome to select.",
         scope="A log event sequence cannot establish which physical instance the original Qwen response supported. The following positive cloud need only be a class-level write."))
    counts=defaultdict(Counter);pool=defaultdict(list);seen=set()
    with gzip.open(timeline,"rt") as f,(out/"episodes.jsonl").open("x") as table:
        for q in map(json.loads,f):
            uid=q["episode_uid"]
            if uid in seen:raise ValueError("Duplicate timeline")
            seen.add(uid);z=inspect_native(q,meta[uid])
            table.write(json.dumps(z)+"\n")
            counts["status"][z["status"]]+=1
            if z["source"]:counts["first_post_and_status"][z["source"]["post"]+"/"+z["status"]]+=1
            if z["following"]:
                pool[z["scene"]].append(z)
                counts["source_post_and_original_outcome"][z["source"]["post"]+"/"+str(z["success"])]+=1
                counts["gap"]["<=6" if z["following"]["gap"]<=6 else ">6"]+=1
    if seen!=set(meta) or len(seen)!=2000:raise ValueError("Not all historical episodes observed")
    selected=[]
    for scene,group in sorted(pool.items()):
        rank=lambda x:hashlib.sha256(("ch4-review-scope-20261212/"+x["uid"]).encode()).hexdigest()
        ordered=sorted(group,key=rank)
        initial=[]
        for short in (True,False):
            x=next((r for r in ordered if (r["following"]["gap"]<=6)==short),None)
            if x:initial.append(x)
        already={r["uid"] for r in initial}
        initial.extend(r for r in ordered if r["uid"] not in already)
        selected.extend(initial[:2])
    save(out/"summary.json",dict(episodes=len(seen),counts=counts,table_sha=digest(out/"episodes.jsonl")))
    save(out/"physical_registration.json",dict(rows=selected,design_sha=digest(out/"design.json"),table_sha=digest(out/"episodes.jsonl")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
