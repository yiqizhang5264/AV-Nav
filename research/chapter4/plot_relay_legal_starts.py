"""Render every prospectively legal weak source and its matched physical alternatives."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from ray_relay_evaluate import keyed
from voxel_context_source import digest,put


COLS=(("relay_stay","原地"),("relay_forward","向前一步"),
      ("relay_straight4","固定向前四步"),("relay_censored","概率距离策略"))
LABELS={"chair":"椅子","sofa":"沙发","tv_monitor":"电视","plant":"绿植","bed":"床","toilet":"马桶"}


def main(base, nav, out):
    metrics=json.loads((nav/"summary.json").read_text())
    file=base/"endpoints/outcomes.jsonl"
    if digest(file.read_bytes()) != metrics["observed_endpoints"]:raise ValueError("Endpoint seal changed")
    cases=keyed(file)
    source=[r for r in json.loads((nav/"rows.json").read_text()) if r.get("source_group")=="legal"]
    source.sort(key=lambda r:(r["scene"],r["row_index"]))
    count=len(source)
    if count!=metrics["source_groups"]["legal"]:raise ValueError("Incomplete source list")
    plt.rcParams.update({"font.family":["Noto Sans CJK JP","AR PL UKai CN","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(count,4,figsize=(14,3.2*count+.8),squeeze=False)
    fig.subplots_adjust(left=.114,right=.985,bottom=.06,top=.918,hspace=.29,wspace=.064)
    fig.suptitle("全部初始合法弱线索的真实相机分支",fontsize=21,y=.985,fontweight="bold")
    fig.text(.55,.952,"180 个前瞻登记起点  ·  49 个弱源  ·  4 个首掩膜匹配合法实例",fontsize=12,ha="center")
    refs=[]
    for i,r in enumerate(source):
        case=cases[r["uid"]]
        folder=base/"endpoints"/(r["scene"]+"_"+str(r["row_index"]))
        figure_row={"uid":r["uid"],"scene":r["scene"],"row":r["row_index"],"instance":r["source_id"],"panels":{}}
        for j,(policy,title) in enumerate(COLS):
            result=r["arms"][policy]
            arm,b=next((name,b) for name,b in case["branches"].items() if b["commands"]==result["commands"])
            rgb=np.asarray(Image.open(folder/(arm+".png")).convert("RGB"))
            if digest(rgb.tobytes())!=b["rgb_sha256"]:raise ValueError("Image hash mismatch")
            ax=axes[i,j];ax.imshow(rgb);ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
            if i==0:ax.set_title(title,fontsize=14,pad=8)
            if j==0:
                ax.set_ylabel(f"{LABELS[r['category']]}  #{r['source_id']}\n{r['scene']}\n起点 {r['row_index']}",
                              rotation=0,labelpad=42,fontsize=10.5,ha="center",va="center")
            if b["detections"]:
                x0,y0,x1,y1=b["detections"][0]["xyxy"]
                ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,edgecolor="#ffb43b",linewidth=1.5,facecolor="none"))
            score="—" if result["top_confidence"] is None else f"{result['top_confidence']:.3f}"
            subtitle=f"分数 {score}    IoU {result['same_source_iou']:.3f}\n可靠像素 {result['legal_measurable']}/{result['eroded_pixels']}"
            if not result["reached"]:subtitle+="    未到位"
            ax.text(.5,-.025,subtitle,transform=ax.transAxes,va="top",ha="center",fontsize=9.3,color="#242424")
            figure_row["panels"][policy]=dict(arm=arm,commands=b["commands"],rgb_hash=b["rgb_sha256"])
        refs.append(figure_row)
    fig.text(.55,.015,"橙框为当前首个检测框。IoU 比较当前首掩膜与原实例。各图均为实际末端；请求相同时复用同一原图。",ha="center",fontsize=10.8)
    out.mkdir(exist_ok=False,parents=True)
    fig.savefig(out/"legal_sources.png",dpi=150,facecolor="white")
    plt.close(fig)
    put(out/"panels.json",dict(endpoints=metrics["observed_endpoints"],sources=refs))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("base","nav","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();main(a.base,a.nav,a.out)
