"""Paired detection measurements on registered archived views, and frozen same-pose render interventions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def sha(path):
    out=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1<<20),b""):
            out.update(buf)
    return out.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("semantic",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--views",type=Path)
    a=p.parse_args()
    root=a.root.resolve()
    wave=root/"experiments/aa_wave1_20261203_01"
    arm=wave/"arms/ep83_A0"
    original=json.loads((arm/"historical_runtime.json").read_text())["paths"]
    sys.path[:]=[str(root/"checkout/beliefmapnav_failure_research/scripts"),*[s for s in original if s]]
    import cv2
    import numpy as np
    import requests
    import torch
    import probe_blacklist_next_detection as ref
    source=[json.loads(l) for l in (a.semantic/"observations.jsonl").read_text().splitlines()]
    if len(source)!=104:
        raise ValueError("Incomplete replay")
    tasks=[]
    for case in source:
        frames=[v for v in case["selected"] if "rendered_stem" in v]
        anchors=[]
        if frames:
            anchors.append(max(frames,key=lambda v:v["historical"]["target_pixels"]))
        if case["uid"].startswith("bxsVRursffK:") and case["category"]=="chair" and frames:
            def bean_pixels(v):
                return sum(i["px"] for i in v["replay_instances"] if i["name"]=="bean bag chair")
            bean=max(frames,key=bean_pixels)
            if bean_pixels(bean)>0 and bean not in anchors:
                anchors.append(bean)
        for v in anchors:
            tasks.append((case,v["t"],"observation",v["rendered_stem"],a.semantic/"frames"))
    if a.views:
        tasks=[]
        byuid={c["uid"]:c for c in source}
        with (a.views/"forks.jsonl").open() as f:
            for line in f:
                v=json.loads(line)
                for name,branch in v["branches"].items():
                    if "rendered_stem" in branch:
                        tasks.append((byuid[v["uid"]],v["t"],name,branch["rendered_stem"],a.views/"frames"))
    a.out.mkdir(exist_ok=False,parents=True)
    meta=json.loads((wave/"services/yolov7.json").read_text())
    wp=Path(meta["weight"]).resolve()
    service=Path(meta["weight"]).parents[1]
    work=Path(meta["cwd"])
    mpath=service/"vlfm/vlm/yolov7.py"
    assert sha(mpath)==meta["module_sha256"]=="ee4dacce1f16080afd33688d00fc40bd60c7fb948f2a7ce8f5be7a04743a8080"
    assert sha(wp)=="b370120a414bf32b5d65fc808e5a32c8d9b3c63902d1bc41894fc9d86eccf9cb"
    policy=wave/"runtime/vlfm/vlm"
    codec=ref.module("named_codec",policy/"server_wrapper.py","cbc78100fa58fa0bafeb281d7423d4f53d8da7be406e9d9249fe51d0cf2ed528")
    actual_port=json.loads((wave/"wave1_summary.json").read_text())["services"]["worker_ports"]["GROUNDING_DINO_PORT"]
    assert int(actual_port)==14181
    session=requests.Session()
    session.trust_env=False
    categories={"sofa":"couch","tv_monitor":"tv","plant":"potted plant"}
    with tempfile.TemporaryDirectory(prefix="model_",dir=a.out) as tmp:
        scratch=Path(tmp)
        (scratch/"yolov7").symlink_to((work/"yolov7").resolve(),target_is_directory=True)
        os.chdir(scratch)
        sys.path.insert(0,str(service))
        from vlfm.vlm import yolov7
        assert Path(yolov7.__file__).resolve()==mpath.resolve()
        model=yolov7.YOLOv7(str(wp))
        assert model.half_precision
        prov=dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),yolo_module=sha(mpath),weight=sha(wp),
                  dino_port=actual_port,runtime=json.loads((arm/"historical_runtime.json").read_text()),
                  script=sha(Path(__file__)),target_views=len(tasks),source=sha(a.semantic/"observations.jsonl"),
                  fork_source=sha(a.views/"forks.jsonl") if a.views else None)
        (a.out/"meta.json").write_text(json.dumps(prov))
        for case,t,branch,stem,d in tasks:
            img=cv2.cvtColor(cv2.imread(str(d/(stem+".png"))),cv2.COLOR_BGR2RGB)
            mask=cv2.imread(str(d/(stem+"_mask.png")),cv2.IMREAD_UNCHANGED)
            assert mask.dtype==np.uint16 and img.shape[:2]==mask.shape
            u=case["uid"]
            category=categories.get(case["category"],case["category"])
            active=sorted(set(np.unique(mask))-{0})
            bounds={}
            for sid in active:
                y,x=np.where(mask==sid)
                bounds[int(sid)]=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
            def measure(raw,phrase,thr):
                boxes=[]
                h,w=mask.shape
                for bb,logit,tag in zip(raw["boxes"],raw["logits"],raw["phrases"]):
                    if tag!=phrase:
                        continue
                    x0,y0,x1,y1=np.rint(np.asarray(bb)*[w,h,w,h]).astype(int)
                    x0,x1=np.clip([x0,x1],0,w)
                    y0,y1=np.clip([y0,y1],0,h)
                    ious={}
                    for sid,(x,y,r,b) in bounds.items():
                        intersection=max(0,min(x1,r)-max(x0,x))*max(0,min(y1,b)-max(y0,y))
                        union=(x1-x0)*(y1-y0)+(r-x)*(b-y)-intersection
                        ious[sid]=float(intersection/union) if union else 0.0
                    boxes.append(dict(logit=float(logit),kept=float(logit)>=thr,xyxy=[int(i) for i in [x0,y0,x1,y1]],ious=ious))
                return dict(phrase=phrase,threshold=thr,boxes=boxes,kept=sum(v["kept"] for v in boxes),
                    hits=sorted(set(sid for b in boxes if b["kept"] for sid,val in b["ious"].items() if val>=0.5)))
            encoded=codec.image_to_str(img,quality=90)
            decoded=yolov7.str_to_image(encoded)
            def dino(prompt):
                r=session.post("http://127.0.0.1:14181/gdino",json=dict(image=encoded,caption=prompt),timeout=(2,40),allow_redirects=False)
                r.raise_for_status()
                return measure(r.json(),prompt,0.4)
            y=measure(model.predict(decoded).to_json(),category,0.8)
            fallback=None if y["kept"] else dino(category)
            compare={}
            if 253 in bounds and u.startswith("bxsVRursffK:") and category=="chair" and branch=="observation":
                compare["chair"]=fallback if fallback is not None else dino("chair")
                compare["bean bag chair"]=dino("bean bag chair")
            item=dict(uid=u,t=t,control=case["control"],branch=branch,category=category,stem=stem,frame_sha256=sha(d/(stem+".png")),bounds=bounds,
                primary=y,fallback=fallback,legal_instance_hits=y["hits"] if y["kept"] else fallback["hits"],
                final_boxes=y["kept"] if y["kept"] else fallback["kept"],prompt_comparison=compare)
            with (a.out/"detections.jsonl").open("a") as f:
                print(json.dumps(item),file=f)
        print(f"Scored {len(tasks)} views",flush=True)
        os.chdir(a.out)
    session.close()


if __name__=="__main__":
    main()
