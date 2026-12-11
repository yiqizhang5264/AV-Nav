"""Verify the RGB -> mask outline -> independently saved Qwen input binding."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = args.episode_run
    name = "side_right2"
    view = next(v for v in json.loads((base / "views/views.json").read_text()) if v["name"] == name)
    observations = (base / "perception/observations.jsonl").read_text().splitlines()
    detected = next(o for o in map(json.loads, observations) if o["name"] == name)
    box = detected["admissions"][0]
    rgb = cv2.cvtColor(cv2.imread(str(base / "views" / f"{name}.png")), cv2.COLOR_BGR2RGB)
    assert digest(rgb.tobytes()) == view["rgb_sha256"] == detected["rgb_sha256"]
    mask = cv2.imread(str(base / "perception" / box["mask"]), cv2.IMREAD_GRAYSCALE)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    outline = cv2.drawContours(rgb.copy(), contours, -1, (255, 0, 0), 2)
    ann_path = base / "perception" / box["annotation"]
    annotated = cv2.cvtColor(cv2.imread(str(ann_path)), cv2.COLOR_BGR2RGB)
    assert np.array_equal(outline, annotated)
    qwen = json.loads(ann_path.with_suffix(".qwen.json").read_text())
    assert digest(annotated.tobytes()) == qwen["rgb_sha256"]
    assert digest(ann_path.read_bytes()) == qwen["png_sha256"]
    record = dict(name=name, t262_native_actions=view["actions"], translation_m=view["translation"],
                  camera_xyz=view["camera_position"], raw_rgb_sha256=view["rgb_sha256"],
                  detector_score=box["score"], outline_reproduced_pixel_for_pixel=True,
                  annotation_pixel_sha256=qwen["rgb_sha256"], annotation_png_sha256=qwen["png_sha256"],
                  qwen_model=qwen["model_info"]["id"], qwen_output=qwen["raw_answer"],
                  qwen_decision=qwen["decision"])
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)


if __name__ == "__main__":
    main()
