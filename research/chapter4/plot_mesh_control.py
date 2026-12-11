"""Render an evidence figure from three real camera views and audited HM3D instance masks."""
import argparse
import gzip
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from semantic_mesh_audit import SemanticScene


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("scene_root",type=Path)
    p.add_argument("audit",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    meta=json.loads((a.source/"protocol.json").read_bytes())
    row=next(x for x in meta["samples"] if x["row_index"]==4259 and x["scene"]=="GGBvSFddQgs")
    tr=next(x for x in map(json.loads,(a.source/"outcomes.jsonl").open()) if x["row_sha256"]==row["row_sha256"])
    scene=SemanticScene((a.scene_root/row["scene_path"]).parent,row["scene"])
    truth={r["arm"]:r for r in json.loads(a.audit.read_bytes()) if r["row_index"]==4259}
    with gzip.open(row["source"],"rt") as f:orientation=json.load(f)["episodes"][4259]["start_rotation"]
    palette={49:(.09,.61,.61),50:(.94,.56,.10),48:(.48,.47,.58),27:(.69,.74,.79)}
    fig,axes=plt.subplots(2,3,figsize=(12.8,6.7))
    for j,(arm,title) in enumerate([("stay","Source view"),("forward","Forward 0.25 m"),("right","Turn right 30°")]):
        ep=tr["branches"][arm];base=a.source/(row["scene"]+"_4259")
        rgb=np.array(Image.open(base/(arm+".png")).convert("RGB"))
        with np.load(base/(arm+".npz")) as f:mask=f["predicted_mask"].astype(bool)
        yaw=-30*tr["prefix"][-1]["right_turns"]+sum(30*((i==2)-(i==3)) for i in ep["commands"])
        _,ids=scene.render(ep["body_world"],orientation,yaw)
        contour,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        annotated=cv2.drawContours(rgb.copy(),contour,-1,(232,45,47),3)
        axes[0,j].imshow(annotated);axes[0,j].set_title(title,fontsize=13,weight="bold")
        ys,xs=np.where(mask);pad=19
        x1,x2=max(0,xs.min()-pad),min(640,xs.max()+pad+1);y1,y2=max(0,ys.min()-pad),min(480,ys.max()+pad+1)
        base_rgb=rgb.astype(float)/255;overlay=np.ones_like(base_rgb)*.97
        overlay[mask]=.76
        for idx,color in palette.items():overlay[(ids==idx)&mask]=color
        axes[1,j].imshow(overlay[y1:y2,x1:x2],interpolation="nearest")
        shares=sum(x["pixels"] for x in truth[arm]["mask_instance_hist"] if x["instance"] in (49,50))/mask.sum()
        axes[1,j].set_title(f'ID 49 + ID 50: {shares:.1%} of the mask',fontsize=11)
        for ax in axes[:,j]:ax.set_xticks([]);ax.set_yticks([])
        axes[0,j].set_xlabel(f'Top detection {ep["detections"][0]["confidence"]:.3f} · Qwen YES at all 3 seeds',fontsize=9)
    fig.suptitle("Real chairs excluded by the episode goal list",fontsize=17,weight="bold",y=.98)
    labels={49:"Chair 49",50:"Chair 50",48:"Kitchen table",27:"Wall"}
    fig.legend(handles=[Patch(facecolor=color,label=labels[i]) for i,color in palette.items()]+
                       [Patch(facecolor=".76",label="Other in mask")],ncol=5,loc="lower center",frameon=False,
                       bbox_to_anchor=(.5,.025),fontsize=10)
    fig.text(.5,.002,"HM3D train · GGBvSFddQgs, row 4259 · No evaluation-eligible chair pixels in any of these three views.",ha="center",fontsize=10)
    fig.subplots_adjust(left=.025,right=.985,top=.89,bottom=.14,wspace=.10,hspace=.24)
    if a.out.exists():raise FileExistsError(a.out)
    fig.savefig(a.out,dpi=170,bbox_inches="tight",facecolor="white");plt.close(fig)


if __name__=="__main__":main()
