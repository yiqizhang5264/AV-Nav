"""Make an auditable small result without distributing raw observations."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    base=args.run
    paths={}
    def read(name):
        data=(base/name).read_bytes()
        paths[name]=hashlib.sha256(data).hexdigest()
        return json.loads(data)
    meta=read("views/render.json")
    views={r["name"]:r for r in read("views/views.json")}
    sensors=read("perception/results.json")
    nav={r["view"]:r for d in ["pointnav_02","pointnav_gate_02"] for r in read(d+"/summary.json")["results"]}
    decision={}
    for path in sorted((base/"perception").glob("*.qwen.json")):
        rec=read("perception/"+path.name)
        decision[path.name.split("_yolov7_")[0]]=rec["decision"]
    assert len(decision)==4
    short=[]
    for r in sensors["results"]:
        v=views[r["name"]]
        boxes=[]
        for b in r["admissions"]:
            trials=b["trials"]
            dist=[t["closest_3d_m"] for t in trials if t["closest_3d_m"] is not None]
            boxes.append(dict(score=b["score"],iou=b["box_instance_ious"],mask_iou=b["mask_iou"],
                              edge=b["policy_too_offset"],closest_range=[min(dist),max(dist)] if dist else [],
                              point_counts=[t["stored_after_clear"] for t in trials],
                              extracted=[t["extracted_points"] for t in trials],
                              admissible=[t["policy_admissible_if_vqa_yes"] for t in trials]))
        n=nav.get(r["name"])
        short.append(dict(name=r["name"],t=v["step"],actions=v["actions"],translation=v["translation"],
                          path=v["path"],gt_px=r["gt_pixels"],dist_to_legal=v["legal_distance"],
                          registered_mae=v["registered_errors"]["mae"],rgb=r["rgb_sha256"],
                          yolo_scores=[b["score"] for b in r["yolo_boxes"]],source=r["source"],accepted=boxes,
                          fresh_qwen_single=decision.get(r["name"]),
                          fixed_goal_branch=None if not n else {k:n[k] for k in
                          ["view","seed","handoff_t","t_terminal","stop","conditional_success","terminal_legal_distance",
                           "goal_navigation_path_m","full_path_m","conditional_spl"]}))
    out=dict(meta=meta, source_run=str(base), scope="15 fixed native suffixes from step 262, five historical frames; last-step forced recheck on four images; conditional fixed-target continuations",
             views=short, one_gate=read("gate_only.json"),goal_identity=read("point_identity.json"),
             model_launch=read("qwen_retry/launch.json")["model_gpu"], model_snapshot=read("qwen_retry/models.json")["data"][0]["root"],
             released=read("qwen_retry/released.json"), source_sha256=paths)
    with args.output.open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print(len(short),len(nav),len(decision))


if __name__=="__main__":
    main()
