"""Illustrate four defined source-mask ownership patterns with original measured RGB and SAM masks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines()]


def main(a):
    fit=rows(a.ownership/"expanded_fit.jsonl");dev=rows(a.ownership/"fresh_development.jsonl")
    real=next(x for x in fit if x["strict_majority"]=="legal_goal" and x["confidence"]<.4)
    three=next(x for x in fit if x["scene"]=="GGBvSFddQgs" and x["row_index"]==4259)
    tv=next(x for x in dev if x["category"]=="tv_monitor" and x["all_mask_instances"] and x["all_mask_instances"][0]["raw"]=="led tv")
    furniture=next(x for x in fit if x["category"]=="sofa" and x["strict_majority"]=="different_raw_label" and x["all_mask_instances"][0]["raw"]=="chair" and not sum(x["legal_pixels"].values()))
    examples=[(real,a.fit,"Weak detection of a legal instance"),(three,a.fit,"Non-goal chairs in the same mask"),
              (tv,a.dev,"A labeled LED TV outside the task goal set"),(furniture,a.fit,"A chair triggered a sofa proposal")]
    fig,axs=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
    meta=[]
    for ax,(src,run,title) in zip(axs.flat,examples):
        directory=run/(src["scene"]+"_"+str(src["row_index"]))
        with Image.open(directory/"stay.png") as im:ax.imshow(im)
        with np.load(directory/"stay.npz") as dat:mask=dat["predicted_mask"].astype(bool)
        ax.contour(mask,levels=[.5],colors=["#00ffff"],linewidths=1.4)
        axis_canvas={z["id"]:z for z in src["all_mask_instances"]}
        if src is three:
            details="chair IDs 49, 50, 52: "+f'{sum(axis_canvas[k]["mask_share"] for k in [49,50,52]):.1%} of mask'
        else:
            s0=src["all_mask_instances"][0]
            details=f'{s0["raw"]} ID {s0["id"]}: {s0["mask_share"]:.1%} of mask'
        t=src["category"].replace("tv_monitor","TV")
        ax.set_title(f'{title}\n{src["scene"]}:{src["row_index"]} | target {t} | YOLO {src["confidence"]:.3f}\n{details}',fontsize=10)
        ax.set_axis_off()
        meta.append(dict(uid=src["uid"],source_sha=src["verified_source_rgb"],mask_sha=src["verified_mask"],title=title,detail=details))
    fig.suptitle("What the first target proposal actually covers",fontsize=17)
    if a.out.exists():raise FileExistsError(a.out)
    fig.savefig(a.out,dpi=140,bbox_inches="tight",facecolor="white");plt.close(fig)
    with a.out.with_suffix(".json").open("x") as f:json.dump(meta,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("ownership","fit","dev","out"):p.add_argument(arg,type=Path)
    main(p.parse_args())
