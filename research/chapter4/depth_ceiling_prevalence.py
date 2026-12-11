"""Count far-saturated pixels in all first-cue masks in the frozen fit/development panels."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def summarize(rows):
    return dict(n=len(rows),any=sum(r["far"]>0 for r in rows),majority=sum(2*r["far"]>=r["pixels"] for r in rows),
        entire=sum(r["far"]==r["pixels"] for r in rows),
        eroded_empty=sum(r["inner"]==0 for r in rows),
        eroded_entire=sum(r["inner"]>0 and r["inner_far"]==r["inner"] for r in rows))


def main(a):
    result={}
    rows_out=[]
    for fold,root,sha in [("fit",a.fit,"ce5a21b2137dc08caf9f9a60e2c3c8de0bbd7a33ea0fbf5bf322bcbe22723b6d"),
                          ("development",a.development,"5b80ae5222a08f1a235711603e703da101f3308e4c23433416b2e8f7af99e413")]:
        prot=json.loads((root/"protocol.json").read_text());assert prot["manifest_sha256"]==sha
        inputs=[json.loads(l) for l in (root/"outcomes.jsonl").read_text().splitlines()]
        eps={d["row_sha256"]:d for d in inputs}
        assert len(inputs)==len(eps)==len(prot["samples"])
        selected=[]
        for e in prot["samples"]:
            ep=eps[e["row_sha256"]]
            if not ep["acquired"]:continue
            p=root/(e["scene"]+"_"+str(e["row_index"]))
            source=json.loads((p/"before_branches.json").read_text())
            z=np.load(p/"stay.npz");mask=z["predicted_mask"];raw=z["depth"]
            assert hashlib.sha256(mask.tobytes()).hexdigest()==source["source_mask_sha256"]
            assert hashlib.sha256(raw.tobytes()).hexdigest()==ep["branches"]["stay"]["depth_sha256"]
            inner=cv2.erode(mask.astype(np.uint8)*255,None,iterations=5)>0
            iou=max((q["mask_iou"] for q in ep["branches"]["stay"]["detections"][0]["gt"]),default=0.)
            row=dict(uid=e["row_sha256"],fold=fold,scene=e["scene"],row_index=e["row_index"],category=e["category"],
                     group="legal" if iou>=.5 else "partial" if iou>0 else "zero",
                     pixels=int(mask.sum()),far=int((mask&(raw>5)).sum()),inner=int(inner.sum()),
                     inner_far=int((inner&(raw>5)).sum()))
            assert row["pixels"]>0
            selected.append(row)
        result[fold]=dict(panel=len(eps),no_cue=len(eps)-len(selected),all=summarize(selected),
            groups={g:summarize([r for r in selected if r["group"]==g]) for g in ("legal","partial","zero")})
        rows_out.extend(selected)
    a.out.mkdir(exist_ok=False,parents=True)
    (a.out/"rows.json").write_text(json.dumps(rows_out))
    (a.out/"summary.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("fit","development","out"):p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
