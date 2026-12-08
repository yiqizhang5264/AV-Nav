"""Apply the established two-stage detector audit to every counterfactual frame containing a legal instance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("routes", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    frames = a.out/"frames"
    frames.mkdir()
    inputs = []
    metadata = {}
    for src in sorted(a.routes.glob("p53*.json")):
        case = json.loads(src.read_text())
        for arm, items in case["arms"].items():
            for step in items["steps"]:
                if not step["pixels"]:
                    continue
                image = a.routes/"positive_frames"/step["image"]
                stem = image.stem
                (frames/image.name).symlink_to(image.resolve())
                height,width = cv2.imread(str(image)).shape[:2]
                border = np.zeros((height,width),dtype=np.uint16)
                # The audited measurement consumes only a bounding box and reads it as
                # extrema per ID. Use two extrema, avoiding any fabricated mask area.
                for sid,(left,top,right,bottom) in step["truth_boxes"].items():
                    border[top,left]=border[bottom-1,right-1]=int(sid)
                if not cv2.imwrite(str(frames/(stem+"_mask.png")),border):
                    raise IOError("Cannot materialize bounding coordinates")
                inputs.append(dict(uid=case["uid"],t=case["t"]+step["k"],
                                   branches={arm:dict(rendered_stem=stem)}))
                metadata[stem] = dict(uid=case["uid"],post_fork=step["k"],pixels=step["pixels"],
                                      source=str(image),truth_boxes=step["truth_boxes"])
    views=a.out/"forks.jsonl"
    views.write_text("".join(json.dumps(rec)+"\n" for rec in inputs))
    (a.out/"input_frames.json").write_text(json.dumps(metadata,indent=2))
    runner=a.root/"named_review_20261207/semantic/detect_named.py"
    if hashlib.sha256(runner.read_bytes()).hexdigest()!="fc9ad26ba0182a1eb3d16a58ec84055838ed81590c982c09d5e3a4dac8361720":
        raise ValueError("Unexpected two-stage audit implementation")
    base=a.root/"experiments/named_review_20261207/semantic/run02"
    subprocess.run([sys.executable,str(runner),str(a.root),str(base),str(a.out/"detections"),
                    "--views",str(a.out)],check=True)


if __name__=="__main__":
    main()
