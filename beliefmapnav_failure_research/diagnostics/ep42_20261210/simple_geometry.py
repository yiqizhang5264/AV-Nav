"""Offline pinhole centering check using recorded detections and same-state native turns."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def rows(path, uid):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            if item["uid"] == uid:
                yield item


def center_choice(box_px, width, horizontal_fov, step_deg):
    if box_px is None:
        return None
    cx = (box_px[0] + box_px[2]) / 2.0
    focal = (width / 2.0) / math.tan(math.radians(horizontal_fov / 2.0))
    bearing = math.degrees(math.atan((cx - width / 2.0) / focal))
    actions = {"original": 0.0, "left30": -step_deg, "right30": step_deg}
    distances = {name: abs(bearing - yaw) for name, yaw in actions.items()}
    return {"center_x_px": cx, "predicted_bearing_deg_right_positive": bearing,
            "absolute_error_deg": distances, "selected": min(distances, key=distances.get)}


def highest_accepted_yolo(rec):
    accepted = [box for box in rec["primary"]["boxes"] if box["kept"]]
    return max(accepted, key=lambda box: box["logit"]) if accepted else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--uid", default="p53SfW6mjZe:42")
    parser.add_argument("--branch-t", type=int, default=260)
    parser.add_argument("--history-t", type=int, default=262)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_files = {name: args.archive / (name + ".jsonl.gz")
                    for name in ("view_detections", "dino_view_pairs", "detections", "forks")}
    dep = next(rec for rec in rows(source_files["view_detections"], args.uid)
               if rec["t"] == args.branch_t and rec["branch"] == "original")
    pair = next(rec for rec in rows(source_files["dino_view_pairs"], args.uid)
                if rec["t"] == args.branch_t and rec["branch"] == "original")
    history = next(rec for rec in rows(source_files["detections"], args.uid)
                   if rec["t"] == args.history_t)
    # Historical worker's stderr.log L155,187-197,203-213. DINO service boxes are normalized XYXY.
    width, height, hfov, turn = 640, 480, 79, 30
    corrected = next(result["raw"] for result in pair["results"]
                     if result["prompt"] == pair["base"] + " .")
    eligible = [(score, box) for score, box, phrase in zip(
        corrected["logits"], corrected["boxes"], corrected["phrases"])
                if score >= 0.4 and phrase == pair["base"]]
    score, norm_box = max(eligible, default=(None, None), key=lambda item: item[0])
    box = [v * size for v, size in zip(norm_box, (width, height, width, height))] if norm_box else None
    proposal = center_choice(box, width, hfov, turn)
    primary = highest_accepted_yolo(history)
    history_choice = center_choice(primary["xyxy"], width, hfov, turn) if primary else None

    # Only now use the already-recorded privileged evidence to evaluate the direction.
    fork = next(rec for rec in rows(source_files["forks"], args.uid) if rec["t"] == args.branch_t)
    if not (fork["evidence_eligible"] and fork["branch_reset_bit_exact"]):
        raise ValueError("Unregistered or mismatched branch state")
    exposed = {name: dict(pixels=branch["pixels"], body_shift_m=branch["body_shift_m"])
               for name, branch in fork["branches"].items()}
    output = {
        "uid": args.uid, "branch_t": args.branch_t, "historical_check_t": args.history_t,
        "width": width, "height": height, "hfov_deg": hfov, "yaw_step_deg": turn,
        "ranking_rule": "argmin absolute horizontal angle between observed 2-D box centre and camera axis after hold/left30/right30",
        "original_chain_boxes_at_branch_origin": dep["final_boxes"],
        "corrected_dino_origin_score": score, "corrected_dino_origin_xyxy_px": box,
        "corrected_dino_origin_plan": proposal,
        "measured_native_branch_pixels": exposed,
        "selected_branch_target_pixels": exposed[proposal["selected"]]["pixels"] if proposal else None,
        "historical_native_yolo_box": ({"score": primary["logit"], "xyxy": primary["xyxy"]} if primary else None),
        "historical_native_yolo_plan": history_choice,
        "historical_native_yolo_plan_executed_here": False,
        "privileged_selection": "Study episode/branch time selected retrospectively. Direction rule uses only the origin detector box and camera model.",
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files.values()},
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
