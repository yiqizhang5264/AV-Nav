"""Offline only: frozen detection on reached stations, through the original JPEG transport."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import cv2
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('reference',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('arms',nargs='+',type=Path)
    args=ap.parse_args()
    code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ref=args.reference
    src=ref/'services'
    meta=json.loads((src/'yolov7.json').read_text())
    module=Path(meta['source_module'])
    assert sha(module)==meta['module_sha256'] and sha(Path(meta['weight']))==meta['weight_sha256']
    sys.path.insert(0,str(module.parents[2]))
    out=args.output
    out.mkdir(exist_ok=False)
    (out/'yolov7').symlink_to((src/'yolov7_work/yolov7').resolve(),target_is_directory=True)
    os.chdir(out)
    from vlfm.vlm.yolov7 import YOLOv7
    from vlfm.vlm.server_wrapper import str_to_image,image_to_str
    # Upstream YOLO lowercases paths when probing availability.
    Path("yolov7-e6e.pt").symlink_to(Path(meta["weight"]))
    net=YOLOv7("yolov7-e6e.pt")
    frames=[(ref/'views',next(x for x in json.loads((ref/'views/views.json').read_text()) if x['name']=='history_262'))]
    for directory in args.arms:
        frames.extend((directory,x) for x in json.loads((directory/'poses.json').read_text()))
    result=[]
    for directory, frame in frames:
        rgb=cv2.cvtColor(cv2.imread(str(directory/(frame['name']+'.png'))),cv2.COLOR_BGR2RGB)
        assert hashlib.sha256(rgb.tobytes()).hexdigest()==frame['rgb_sha256']
        image=str_to_image(image_to_str(rgb,quality=90))
        obj=net.predict(image).to_json()
        entry=dict(folder=str(directory),name=frame['name'],image=frame['rgb_sha256'],output=obj)
        result.append(entry)
        print(entry['name'],obj,flush=True)
    with (out/'detections.json').open('x') as fp:
        json.dump(dict(commit=code,module=meta['module_sha256'],weight=meta['weight_sha256'],
                       quality=90,results=result),fp,indent=2)


if __name__=='__main__':
    main()
