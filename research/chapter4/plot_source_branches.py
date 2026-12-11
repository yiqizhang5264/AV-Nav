"""Plot the source example(s) meeting a declared condition, from real native RGB."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


def match(branch, ident):
    candidates = []
    for box in branch["detections"]:
        for inst in box["gt"]:
            if inst["instance"]==ident and inst["mask_iou"] >= .5:
                candidates.append((box["confidence"], inst["mask_iou"], box["xyxy"]))
    return max(candidates, default=None)


def source_instance(row):
    first = row["branches"]["stay"]["detections"][0]
    best = max(first["gt"],key=lambda v:v["mask_iou"])
    return best["instance"] if best["mask_iou"]>=.5 else None


def choose(rows, desired):
    for row in rows:
        if not row["acquired"]:
            continue
        ident=source_instance(row)
        if ident is None:
            continue
        br=row["branches"]
        src=match(br["stay"],ident)
        available = [k for k in br if br[k]["achieved"]]
        if desired=="extended_gain" and src and src[0]<.8:
            stronger = [k for k in available if k.endswith("_aim") and match(br[k],ident) and match(br[k],ident)[0]>=.8]
            if stronger and not any(match(br[k],ident) and match(br[k],ident)[0]>=.8
                                    for k in available if not k.endswith("_aim")):
                winner = min(stronger,key=lambda k:(len(br[k]["commands"]),k))
                return row,ident,["stay","forward","diagonal_left",winner]
        if desired=="source_sufficient" and src and src[0]>=.8:
            lost = [k for k in available if not match(br[k],ident)]
            if lost:
                cheapest=min(lost,key=lambda k:(len(br[k]["commands"]),k))
                alternatives=[k for k in available if k not in {"stay","forward",cheapest}]
                return row,ident,["stay","forward",cheapest,min(alternatives,key=lambda k:(len(br[k]["commands"]),k))]
    raise ValueError("No source case met the registered figure condition " + desired)


def draw(run, condition, out):
    rows = [json.loads(s) for s in (run/"outcomes.jsonl").read_bytes().splitlines()]
    row, ident, actions = choose(rows,condition)
    category, scene, index = row["category"],row["scene"],row["row_index"]
    fig, axes=plt.subplots(2, 2, figsize=(11,9))
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{category} | {scene} | source row {index} | instance {ident}",fontsize=16)
    facts=[]
    for ax,action in zip(axes.flat,actions):
        branch=row["branches"][action]
        path=run/(scene+"_"+str(index))/(action+".png")
        info=match(branch,ident)
        with Image.open(path) as im:
            ax.imshow(im)
        if info:
            conf,iou,box=info
            x,y,x2,y2=box
            ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor="#26ffe3",linewidth=2))
            label=f"YOLO {conf:.3f} | SAM IoU {iou:.3f}"
        else:
            label="No target detection with source-instance IoU >= 0.50"
        cost=len(branch["commands"])
        ax.set_title(f"{action.replace('_',' ')} | {cost} action{'s' if cost!=1 else ''}\n{label}",fontsize=10)
        ax.axis("off")
        facts.append(dict(action=action,commands=cost,conf=None if not info else info[0],mask_iou=None if not info else info[1]))
    fig.text(.5,.012,"Identical first-cue camera state. Each branch executes native actions. Boxes show detections matched offline to the same legal instance.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.97))
    if out.exists():
        raise FileExistsError(out)
    fig.savefig(out,dpi=130)
    plt.close(fig)
    with out.with_suffix(".json").open("x") as handle:
        json.dump(dict(source_hash=row["row_sha256"],source_rgb=row["prefix"][-1]["rgb_sha256"],condition=condition,
                       scene=scene,category=category,index=index,instance=ident,panels=facts),handle,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("condition",choices=("extended_gain","source_sufficient"))
    p.add_argument("out",type=Path)
    a=p.parse_args()
    draw(a.run,a.condition,a.out)
