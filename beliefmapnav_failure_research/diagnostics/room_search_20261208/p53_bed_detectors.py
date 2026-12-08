"""Compare original detector, DINO text correction, and mask edge filter on frozen bed views."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deployed_offset(path, cv, np):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BaseObjectNavPolicy")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "too_offset")
    env = dict(cv2=cv, np=np)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), env)
    return env["too_offset"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "trajectory", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    wave = a.root / "experiments/aa_wave1_20261203_01"
    ym = json.loads((wave / "services/yolov7.json").read_text())
    sm = json.loads((wave / "services/sam.json").read_text())
    root = Path(ym["weight"]).parents[1]
    assert root == Path(sm["weight"]).parents[1]
    runtime = json.loads((wave / "arms/ep83_A0/historical_runtime.json").read_text())
    sys.path[:] = [str(root), *[s for s in runtime["paths"] if s]]
    import cv2
    import numpy as np
    import requests
    from vlfm.vlm import sam, yolov7, server_wrapper
    policy = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b/vlfm/policy/base_objectnav_policy.py")
    offset = deployed_offset(policy, cv2, np)
    checks = {Path(ym["weight"]): "b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb",
              Path(sm["weight"]): "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f",
              Path(sam.__file__): sm["module_sha256"], Path(yolov7.__file__): ym["module_sha256"],
              policy: "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d"}
    for f, digest in checks.items():
        assert sha(f) == digest, f
    a.out.mkdir(parents=True, exist_ok=False)
    os.chdir(a.out)
    Path("yolov7").symlink_to((Path(ym["cwd"]) / "yolov7").resolve(), target_is_directory=True)
    yolo = yolov7.YOLOv7(ym["weight"])
    segmenter = sam.MobileSAM(sm["weight"])
    session = requests.Session()
    session.trust_env = False
    assert yolo.half_precision
    vis = json.loads((a.trajectory / "summary.json").read_text())
    stems = ["t160_original", "t160_left30", "t160_right30"]
    for ln in (a.trajectory / "trajectory.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r["vqa_reject"] and r["legal_pixels"]:
            stems.append(f"original_{r['t']}")
    results = []
    for stem in stems:
        base = a.trajectory / "frames"
        rgb = cv2.cvtColor(cv2.imread(str(base / (stem + ".png"))), cv2.COLOR_BGR2RGB)
        labels = cv2.imread(str(base / (stem + "_mask.png")), cv2.IMREAD_UNCHANGED)
        h, w = labels.shape
        gts = {}
        for sid in np.unique(labels):
            if sid:
                yy, xx = np.where(labels == sid)
                gts[int(sid)] = (int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1))
        wire = server_wrapper.image_to_str(rgb, quality=90)
        image = server_wrapper.str_to_image(wire)
        raw = {"yolov7": yolo.predict(image).to_json()}
        for cap in ["bed", "bed ."]:
            resp = session.post("http://127.0.0.1:14181/gdino", json={"image": wire, "caption": cap}, timeout=(2,30))
            resp.raise_for_status()
            raw[cap] = resp.json()
        detections = {}
        for name, result in raw.items():
            boxes = []
            for i, (rect, prob, tag) in enumerate(zip(result["boxes"], result["logits"], result["phrases"])):
                if tag != "bed":
                    continue
                xyxy = (np.array(rect) * [w,h,w,h])
                x,y,r,b = np.rint(xyxy).astype(int)
                mask = segmenter.segment_bbox(image, xyxy.tolist()).astype(np.uint8)
                by_id = {}
                for sid, (gx,gy,gr,gb) in gts.items():
                    inter = max(0, min(gr,r)-max(gx,x)) * max(0,min(gb,b)-max(gy,y))
                    union = (r-x)*(b-y)+(gr-gx)*(gb-gy)-inter
                    pix_inter = np.count_nonzero((labels == sid) & (mask != 0))
                    pix_union = np.count_nonzero((labels == sid) | (mask != 0))
                    by_id[sid] = dict(box_iou=float(inter/union), mask_iou=pix_inter/pix_union)
                contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                colored = cv2.drawContours(rgb.copy(), contours, -1, (255,0,0), 2)
                annotation = f"{stem}_{name.replace(' .','_suffix')}_{i}.png"
                assert cv2.imwrite(annotation, cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
                boxes.append(dict(phrase=tag, score=float(prob), box=[int(k) for k in [x,y,r,b]],
                                  accepted_score=prob>=(.8 if name=="yolov7" else .4), gt_overlap=by_id,
                                  mask_pixels=int(mask.sum()), mask_rect=cv2.boundingRect(mask),
                                  too_offset=bool(offset(None, mask)), annotation=annotation))
            detections[name] = boxes
        results.append(dict(view=stem, gt_pixels=int(np.count_nonzero(labels)), bounds=gts,
                            frame_sha256=sha(base / (stem+".png")), wire_sha256=hashlib.sha256(wire.encode()).hexdigest(),
                            detections=detections))
    session.close()
    out = dict(script_sha=sha(Path(__file__)), checks={str(f):v for f,v in checks.items()},
               action_sha=vis["action_sha256"], dino_endpoint="127.0.0.1:14181/gdino", results=results)
    with (a.out / "result.json").open("x") as f:
        json.dump(out,f,indent=2)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
