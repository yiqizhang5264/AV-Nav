"""Quantify actual gains in visible target pixels and SAM coverage across all six cost-study prefixes."""
import argparse
import json
from pathlib import Path

import numpy as np
from masked_view_updates import require,semantic_truth


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("registration",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();choices=json.loads(a.registration.read_bytes())["subjects"]
    trials={r["row_sha256"]:r for r in map(json.loads,(a.source/"outcomes.jsonl").read_bytes().splitlines())}
    out=[]
    for s in choices:
        case=trials[s["key"]];folder=a.source/(case["scene"]+"_"+str(case["row_index"]))
        _,source_id=semantic_truth(case["branches"]["stay"]["detections"][0])
        for arm,b in case["branches"].items():
            with np.load(folder/(arm+".npz")) as f:
                depth=f["depth"];mask=f["predicted_mask"].astype(bool)
            det=b["detections"][0] if b["detections"] else None
            n=int(mask.sum())
            target_pixels=b["legal_pixels"].get(str(source_id)) if source_id is not None else None
            iou=next((x["mask_iou"] for x in det["gt"] if int(x["instance"])==source_id),0.) if det and source_id is not None else None
            overlap=None
            if target_pixels is not None and iou is not None:
                raw=iou*(n+target_pixels)/(1+iou)
                require(abs(raw-round(raw))<.001,"recorded native IoU does not match mask census");overlap=round(raw)
            valid=depth[mask&np.isfinite(depth)&(depth>0)]
            # Detection width/height and edge contact refer to the returned
            # image-plane box, not the physical extent of the object.
            bbox=list(map(float,det["xyxy"])) if det else None;h,w=depth.shape
            edge=bool(bbox and (bbox[0]<1 or bbox[1]<1 or bbox[2]>w-1 or bbox[3]>h-1))
            out.append(dict(key=case["row_sha256"],scene=case["scene"],row_index=case["row_index"],category=case["category"],role=s["role"],
                            arm=arm,achieved=b["achieved"],source_instance=source_id,true_visible_pixels=target_pixels,
                            fraction_of_image=target_pixels/(h*w) if target_pixels is not None else None,mask_pixels=n,mask_iou=iou,
                            mask_true_instance_intersection_pixels=overlap,mask_precision=overlap/n if overlap is not None and n else None,
                            mask_recall=overlap/target_pixels if overlap is not None and target_pixels else None,
                            bbox=bbox,edge_contact=edge,score=det["confidence"] if det else None,
                            mask_median_axial_depth_m=float(np.median(valid)) if len(valid) else None,
                            mask_xy_center_normalized=[(bbox[0]+bbox[2])/(2*w),(bbox[1]+bbox[3])/(2*h)] if bbox else None,
                            actual_m=sum(v["moved_m"] for v in b["motions"]),commands=len(b["motions"])))
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"observations.jsonl").open("x") as f:
        for row in out:f.write(json.dumps(row,allow_nan=False)+"\n")
    print("accounted",len(out),"camera endpoints")


if __name__=="__main__":main()
