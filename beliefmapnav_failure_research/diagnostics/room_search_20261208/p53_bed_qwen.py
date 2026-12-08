"""Run deployed visual review on the two alternative candidate pipelines using the local historical model."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "frames", "detectors", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--qwen-port", type=int, default=16660)
    a = p.parse_args()
    wave = a.root / "experiments/aa_wave1_20261203_01"
    service = Path(json.loads((wave/"services/sam.json").read_text())["weight"]).parents[1]
    sys.path[:] = [str(service), *[s for s in json.loads((wave/"arms/ep83_A0/historical_runtime.json").read_text())["paths"] if s]]
    import cv2
    import httpx
    import numpy as np
    from openai import OpenAI
    from vlfm.vlm.sam import MobileSAMClient
    segmenter = MobileSAMClient(port=16683)
    deployed = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b/vlfm")
    spec = importlib.util.spec_from_file_location("p53_frozen_vqa", deployed/"vlm/openai_api.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    q = api.OpenAI_API.__new__(api.OpenAI_API)
    timeout = httpx.Timeout(600., connect=5.)
    url = f"http://127.0.0.1:{a.qwen_port}/v1"
    q.gpt_client = OpenAI(api_key="local", base_url=url, timeout=timeout, max_retries=0,
                          http_client=httpx.Client(trust_env=False, timeout=timeout))
    q.request_kwargs = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    q.model = "Qwen/Qwen3.5-9B"
    tree = ast.parse((deployed/"policy/base_objectnav_policy.py").read_text())
    parse_ast = next(fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name=="parse_vqa_binary_answer")
    env = {"re":re}
    exec(compile(ast.Module(body=[parse_ast],type_ignores=[]),"<deployment>", "exec"),env)
    detectors = json.loads((a.detectors/"result.json").read_text())
    a.out.mkdir(parents=True, exist_ok=False)
    for name in ["t160_original","t160_right30"]:
        rec = next(r for r in detectors["results"] if r["view"]==name)
        img = cv2.cvtColor(cv2.imread(str(a.frames/(name+".png"))),cv2.COLOR_BGR2RGB)
        gt = cv2.imread(str(a.frames/(name+"_mask.png")), cv2.IMREAD_UNCHANGED)
        for branch in ["weak_yolo", "corrected_dino"]:
            key = "yolov7" if branch == "weak_yolo" else "bed ."
            # The weak arm only admits scores in [0.70,0.80) in addition to the normal threshold.
            boxes = [b for b in rec["detections"][key] if b["score"] >= (.70 if branch=="weak_yolo" else .40)]
            if not boxes:
                raise RuntimeError(f"No {name}/{branch} candidate")
            selection = 0
            colour_answer = None
            if len(boxes)>1:
                # Deployment recomputes a mask on the multi-colour-annotated image for each following box.
                rgb = img.copy()
                palette = [(255,0,0),(0,255,0),(0,0,255)]
                names = ["red","green","blue"][:len(boxes)]
                for i,b in enumerate(boxes):
                    raw = b.get("bbox_denorm")
                    if raw is None:
                        raise ValueError("Floating point detector boxes required for exact SAM replay")
                    m = segmenter.segment_bbox(rgb,raw).astype(np.uint8)
                    cc,_ = cv2.findContours(m,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
                    rgb = cv2.drawContours(rgb,cc,-1,palette[i],2)
                colour_answer = q.detection_choise(rgb,"bed",names)
                selection = next((i for i,n in enumerate(names) if n in colour_answer.lower()),0)
            box = boxes[selection]
            im = cv2.cvtColor(cv2.imread(str(a.detectors/box["annotation"])),cv2.COLOR_BGR2RGB)
            answer = q.detection_refinement(im,"bed")
            try:
                decision = env["parse_vqa_binary_answer"](answer)
            except ValueError:
                decision = "no"
            out = dict(view=name, branch=branch, kept=len(boxes), choice_raw=colour_answer, chosen_index=selection,
                       score=box["score"], box=box["box"], overlap=box["gt_overlap"], target_pixels=int((gt!=0).sum()),
                       too_offset=box["too_offset"], answer=answer, decision=decision,
                       allowed_to_call_cloud_update=decision=="yes" and not box["too_offset"],
                       annotation=box["annotation"], vqa_annotation_array_sha256=hashlib.sha256(im).hexdigest())
            with (a.out/"records.jsonl").open("a") as f:
                print(json.dumps(out),file=f)
            print(name,branch,selection,decision,box["too_offset"],flush=True)
    (a.out/"models.json").write_text(json.dumps(dict(qwen_model=q.model, url=url,
          settings=q.request_kwargs, sam_port=16683, detector_input_sha256=hashlib.sha256((a.detectors/"result.json").read_bytes()).hexdigest(),
          vqa_source_sha256=hashlib.sha256((deployed/"vlm/openai_api.py").read_bytes()).hexdigest()),indent=2))


if __name__ == "__main__":
    main()
