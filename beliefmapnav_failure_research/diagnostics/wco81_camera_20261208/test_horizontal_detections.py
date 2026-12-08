"""Run the deployment's YOLO model and wire codec on paired native RGB observations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
import torch


def overlap(a, b):
    if b is None:
        return 0.0
    width, height = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = width * height
    return float(intersection / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection))


def run(args):
    meta = json.loads(args.detector.read_text())
    source, weight = Path(meta['source_module']), Path(meta['weight'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != meta['module_sha256']:
        raise ValueError('Detector source mismatch')
    if hashlib.sha256(weight.read_bytes()).hexdigest() != meta['weight_sha256']:
        raise ValueError('Detector weight mismatch')
    if not torch.cuda.is_available():
        raise ValueError('Original deployment requires GPU inference for this comparison')
    root = source.parents[2]
    sys.path.insert(0, str(root))
    cases = {s['t']: s for s in map(json.loads, args.steps.read_text().splitlines())}
    out = dict(backend='YOLOv7 FP16', weight_sha256=meta['weight_sha256'], source_sha256=meta['module_sha256'],
               steps_file_sha256=hashlib.sha256(args.steps.read_bytes()).hexdigest(), samples=[])
    prior_dir = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='wco81_yolo_', dir=args.output.parent) as work:
        try:
            os.chdir(work)
            Path('yolov7').symlink_to((root / 'yolov7').resolve(), target_is_directory=True)
            Path('data').symlink_to(weight.parent, target_is_directory=True)
            from vlfm.vlm.yolov7 import YOLOv7
            from vlfm.vlm.server_wrapper import image_to_str, str_to_image
            model = YOLOv7(str(Path('data') / weight.name))
            for t in (253, 254, 273):
                for pose in ('original', 'level'):
                    base = f'{pose}_{t}'
                    rgb = cv2.cvtColor(cv2.imread(str(args.frames / (base + '.png'))), cv2.COLOR_BGR2RGB)
                    labels = cv2.imread(str(args.frames / (base + '_mask.png')), cv2.IMREAD_UNCHANGED)
                    h, w = labels.shape
                    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                    if digest != cases[t][pose + '_rgb_sha']:
                        raise ValueError(f'Input differs from audited RGB: {base}')
                    ys, xs = np.where(labels == 554)
                    truth = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) if xs.size else None
                    wire = image_to_str(rgb, quality=90)
                    with torch.inference_mode():
                        response = model.predict(str_to_image(wire)).to_json()
                    found = []
                    for box, score, category in zip(response['boxes'], response['logits'], response['phrases']):
                        if category == 'toilet':
                            box_px = np.array(box) * [w, h, w, h]
                            found.append(dict(confidence=float(score), box=box_px.tolist(), iou_with_554=overlap(box_px, truth)))
                    row = dict(t=t, pose=pose, rgb_sha256=digest, wire_sha256=hashlib.sha256(wire.encode()).hexdigest(),
                               gt_pixels=int(xs.size), gt_box=truth.tolist() if truth is not None else None, toilet=found)
                    out['samples'].append(row)
        finally:
            os.chdir(prior_dir)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('detector', 'steps', 'frames', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    for name in vars(args):
        setattr(args, name, getattr(args, name).resolve())
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run(args)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    for s in result['samples']:
        print(s['t'], s['pose'], s['gt_pixels'], [(v['confidence'], v['iou_with_554']) for v in s['toilet']])
