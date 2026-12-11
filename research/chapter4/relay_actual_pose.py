"""Post-unblinding sensitivity to real images, XY arrival and goal-instance substitution."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ray_relay_evaluate import ARMS,keyed
from voxel_context_source import digest,put


def planned_offset(quat, turns, commands):
    local=Rotation.from_euler("y",-30*turns,degrees=True)
    inc=Rotation.from_euler("y",30,degrees=True)
    origin=Rotation.from_quat(quat)
    offset=np.zeros(3)
    for action in commands:
        if action==1:offset+=(origin*local).apply([0,0,-.25])
        elif action==2:local=local*inc
        elif action==3:local=local*inc.inv()
        else:raise ValueError("Unexpected action")
    return offset


def run(base,nav,out):
    primary=json.loads((nav/"summary.json").read_bytes())
    file=base/"endpoints/outcomes.jsonl"
    if digest(file.read_bytes())!=primary["observed_endpoints"]:raise ValueError("Wrong physical cohort")
    cases=keyed(file)
    plan=keyed(base/"locked/choices.jsonl")
    episodes={e["row_sha256"]:e for e in json.loads((base/"registration/manifest.json").read_text())["rows"]}
    source={s["uid"]:s for s in json.loads((nav/"rows.json").read_text())}
    if len(cases)!=180 or not set(cases)==set(plan)==set(episodes)==set(source):raise ValueError("Missing start")
    summary={}; physical=Counter(); rows=[]
    for uid,c in cases.items():
        if not c["branches"]:continue
        meta=episodes[uid];src=source[uid]
        start=np.array(c["branches"]["stay"]["body_world"])
        turns=c["prefix"][-1]["right_turns"]
        modes=plan[uid]["controls"]
        for name,v in c["branches"].items():
            if v["commands"]!=plan[uid]["commands"][name]:raise ValueError("Incorrect physical action binding")
            vec=np.array(v["body_world"])-start
            expected=planned_offset(meta["start_rotation"],turns,v["commands"])
            residual=float(np.linalg.norm((vec-expected)[[0,2]]))
            xy=residual<=.05
            nominal=v["achieved"]
            collision=any(m["collision"] for m in v["motions"])
            physical["total"]+=1
            physical["nominal_miss"]+=not nominal
            physical["nominal_miss_collision"]+=not nominal and collision
            physical["nominal_miss_but_xy"]+=not nominal and xy
            physical["nominal_miss_but_xy_and_no_collision"]+=not nominal and xy and not collision
            physical["nominal_miss_but_xy_elevation_gt_10cm"]+=not nominal and xy and abs(float(vec[1]))>.1
            physical["nominal_hit_but_xy_miss"]+=nominal and not xy
            d=v["detections"][0] if v["detections"] else None
            matches=[g["instance"] for g in d["gt"] if g["mask_iou"]>=.5] if d else []
            if len(matches)>1:raise ValueError("Ambiguous legal instance")
            matched=matches[0] if matches else None;source_id=src.get("source_id")
            same=source_id is not None and matched==source_id
            any_legal=matched is not None
            strong=bool(d and d["confidence"]>=.8)
            near=v["near_surface"]
            reliable=any_legal and 2*near["legal_measurable_pixels"].get(str(matched),0)>=max(200,near["eroded_pixels"])
            row=dict(uid=uid,arm=name,commands=v["commands"],source_group=src.get("source_group",src["status"]),instance=matched,
                     source_instance=source_id,scene=c["scene"],row_index=c["row_index"],actual_dy=float(vec[1]),horizontal_error=residual,
                     collision=collision,nominal=nominal,horizontal=xy,same=same,any_legal=any_legal,strong=strong,reliable=reliable)
            rows.append(row)
            if src["status"]!="weak":continue
            for p in ARMS:
                if modes["relay/"+p]!=name:continue
                for condition,reached in (("registered",nominal),("horizontal_5cm",xy),("all_real_images",True)):
                    z=summary.setdefault(condition,{}).setdefault(p,Counter())
                    z["weak"]+=1;z["included"]+=bool(reached)
                    if reached:
                        z["same"]+=same;z["any_legal"]+=any_legal
                        z["any_legal_strong"]+=any_legal and strong
                        z["any_legal_strong_reliable"]+=reliable and strong
                        z["same_strong_reliable"]+=same and strong and reliable
                        z["different_legal_from_legal"]+=source_id is not None and any_legal and not same
    out.mkdir(parents=True,exist_ok=False)
    put(out/"summary.json",dict(n=180,endpoint_sha=primary["observed_endpoints"],physical=physical,by_policy=summary))
    put(out/"rows.json",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("base","nav","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.base,a.nav,a.out)
