"""Plot the two route opportunities and two bed views, marking simulator target extents."""
import argparse
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


def main(root, out):
    font_path = subprocess.check_output(["fc-match","-f","%{file}","Noto Sans CJK SC"],text=True)
    font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    routes = root/"experiments/room_route_oracle_01"
    beds = root/"experiments/p53_bed_20261208_02/frames"
    frames = []
    for episode, k, label in [(91,116,"YOLO 0.843，Qwen 通过"), (50,112,"历史检测链无保留框")]:
        r = json.loads((routes/f"p53SfW6mjZe_{episode}.json").read_text())
        v, = [s for s in r["arms"]["alternative"]["steps"] if s["k"]==k]
        frames.append((routes/"positive_frames"/v["image"], v["truth_boxes"]["202"],
            f"找马桶 · ep{episode} · 备选路线环视 t{r['t']+k}",
            f"马桶 #202 可见 {v['pixels']:,} 像素   /   {label}"))
    for key,title,label in [("original","原朝向","修正 DINO 后仍被 Qwen 拒绝"),
                             ("right30","原地右转 30°","修正 DINO 后 Qwen 通过")]:
        stem = f"t160_{key}"
        labels = np.asarray(Image.open(beds/(stem+"_mask.png")))
        y,x = np.where(labels==194)
        frames.append((beds/(stem+".png"), [x.min(),y.min(),x.max()+1,y.max()+1],
            f"找床 · ep49 · t160 位姿 · {title}",
            f"床 #194 可见 {len(x):,} 像素   /   {label}"))
    fig,axes=plt.subplots(2,2,figsize=(12.8,10.5))
    for ax,(path,(x0,y0,x1,y1),title,caption) in zip(axes.flat,frames):
        img=np.asarray(Image.open(path).convert("RGB"))
        ax.imshow(img)
        ax.add_patch(Rectangle((x0,y0), x1-x0, y1-y0, facecolor="none",
                     edgecolor="#00ffd0",linewidth=1.8))
        ax.set_title(title,loc="left",fontsize=14,color="#172737",pad=7)
        ax.set_xlabel(caption,fontsize=11,ha="left",x=0)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=.025,right=.975,top=.95,bottom=.065,wspace=.06,hspace=.25)
    fig.text(.03,.017,"青框标记合法实例可见像素的外接框。上排取自导航网格引导抵达后追加的环视，下排取自同一位置的定向观测试验。",
             fontsize=10,color="#334452")
    with out.open("xb") as f:
        fig.savefig(f,format="png",dpi=140,bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.root,a.out)
