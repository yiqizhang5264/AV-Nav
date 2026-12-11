"""Distinguish marginal camera opportunities from gains already present on the actual next actions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def hit(detections,sid):
    return any(d["confidence"]>=.8 and any(g["mask_iou"]>=.5 and (sid is None or g["instance"]==sid) for g in d["legal"]) for d in detections)


def feature(row):
    out={k:row[k] for k in ("uid","status")}
    if "prefix_start" not in row:return out
    out.update(category=row["category"],n_source_steps=row["examined_actions"],n_pre_cue_tested=len(row.get("tested",[])),
               map_complete=row["source_goals"]["all_exact"],source_geometry=row["terminal_geometry"]["passed"],
               map_unknown=len(row["source_goals"]["unresolved"]),bound_status=Counter(q["binding"] for q in row.get("jpeg_binding",[])),
               native_pose_crosscheck=row["native_pose_crosscheck"])
    if "source_detections" not in row:return out
    sid=row["source_instance"]
    top=row["source_detections"][0]; match=max(top["legal"],key=lambda q:q["mask_iou"],default={})
    out.update(cue_t=row["cue_t"],source_role=row["source_role"],source_instance=sid,source_score=top["confidence"],
               top_legal_iou=match.get("mask_iou"),legal_pixels=sum(g["pixels"] for g in top["legal"]),source_box=top["xyxy"],
               source_pose=row["source_pose"],same_category_nonlegal_fraction=row["source_same_category_nonlegal_fraction"],timing={})
    for scope,target in (("any_valid_legal",None),("same_source",sid)):
        if scope=="same_source" and sid is None:continue
        src=hit(row["source_detections"],target)
        route=row["ordinary"]
        def actual(cost):
            part=route[:cost]
            available=[x for x in part if x["bound"]]
            reals=[x["t"] for x in available if hit(x["detections"],target)]
            return dict(cost=cost,actual_steps=len(part),bound_steps=len(available),hits=reals,
                        observed_success=bool(reals),complete_negative=not reals and len(available)==len(part)==cost)
        branches={}
        for name,b in row["branches"].items():
            if not b["trace"]:continue
            cost=len(b["trace"])
            bound=True;success=[]
            for z in b["trace"]:
                bound=bound and z["achieved"]
                if bound and hit(z["detections"],target):success.append(z["cost"])
            orig=actual(cost)
            branches[name]=dict(cost=cost,plan_reached=b["achieved"],hits=success,original_at_same_cost=orig,
                                terminal_hit=bool(b["achieved"] and hit(b["trace"][-1]["detections"],target)),
                                new_beyond_source_and_actual=bool(not src and success and orig["complete_negative"]),
                                actual_only=bool(not src and orig["observed_success"] and not success))
        out["timing"][scope]=dict(source_hit=src,actual_next_six=actual(6),branches=branches)
    return out


def main(a):
    registry=read(a.registration);keys=[r["uid"] for r in registry["chosen"]]
    all_rows=[];data_source=[]
    for parent in a.runs:
        rows=[json.loads(l) for l in (parent/"rows.jsonl").read_bytes().splitlines()]
        if len(rows)!=read(parent/"complete.json")["n"] or {r["uid"] for r in rows}!=set(read(parent/"protocol.json")["uids"]):raise ValueError("Incomplete preregistered wave")
        all_rows.extend(rows);data_source.append(dict(root=str(parent),sha=hashlib.sha256((parent/"rows.jsonl").read_bytes()).hexdigest()))
    if len(all_rows)!=len(keys) or {r["uid"] for r in all_rows}!=set(keys):raise ValueError("Missing or duplicate registered historical episodes")
    rows=[feature(r) for r in all_rows]
    groups=Counter(r["status"] for r in rows);roles=Counter(r["source_role"] for r in rows if "source_role" in r);cues=[r for r in rows if "source_role" in r]
    effects={}
    for scope in ("any_valid_legal","same_source"):
        eligible=[r for r in cues if scope in r["timing"]]
        comps=[r["timing"][scope] for r in eligible]
        effects[scope]=dict(n=len(eligible),initially_strong=sum(x["source_hit"] for x in comps),
            actual_next_six_new=sum(not x["source_hit"] and x["actual_next_six"]["observed_success"] for x in comps),
            actual_next_six_incomplete_unknown=sum(not x["source_hit"] and not x["actual_next_six"]["observed_success"] and not x["actual_next_six"]["complete_negative"] for x in comps),
            any_controlled_within_six_new=sum(not x["source_hit"] and any(any(j<=6 for j in b["hits"]) for b in x["branches"].values()) for x in comps),
            controlled_unique_beyond_actual_route=[r["uid"] for r in eligible if any(z["new_beyond_source_and_actual"] for z in r["timing"][scope]["branches"].values())])
    with a.out.open("x") as f:json.dump(dict(n=len(rows),status=groups,source_role=roles,total_source_steps=sum(r.get("n_source_steps",0) for r in rows),
        reached_measurement=sum(r.get("source_geometry",False) for r in rows),source_frames_queried_before_freeze=sum(r.get("n_pre_cue_tested",0) for r in rows),
        photos=sum(sum(r.get("bound_status",{}).values()) for r in rows),scope_results=effects,
        partial_goal_map_rows=[r["uid"] for r in rows if r.get("map_complete")==False],input_sources=data_source,
        interpretation="Historical JPEG camera agreement is approximate; geometry checked independently. Any valid positive in a partial goal inventory is real; observed negatives only apply to the verified subset. Costs count return-to-gaze and forward. The first continuous ordinary explore segment truncates at 24 observed actions. No simulator STOP, Qwen or S(R/PL) change is measured.",rows=rows),f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("registration",type=Path);p.add_argument("out",type=Path);p.add_argument("runs",nargs="+",type=Path);main(p.parse_args())
