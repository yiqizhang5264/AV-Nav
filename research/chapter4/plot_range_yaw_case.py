"""Generate an untracked evidence figure from the fully measured historical chair example."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.spatial.transform import Rotation

from range_realized_views import end_projection
from voxel_context_source import digest,put


def zoom(x,y):
    lo,hi=np.percentile(x,[0,100])
    down,up=np.percentile(y,[0,100])
    width=max(150.,hi-lo+36,(up-down+28)*1.4)
    width=min(640.,width);height=min(480.,width/1.4)
    x0=np.clip((lo+hi-width)/2,0,640-width)
    y0=np.clip((down+up-height)/2,0,480-height)
    return x0,y0,width,height


def main(a):
    original=next(r for r in map(json.loads,(a.views/"outcomes.jsonl").open())
                  if r["scene"]=="DoSbsoo4EAg" and r["row_index"]==36851)
    uid=original["row_sha256"];sample=next(r for r in json.loads((a.views/"protocol.json").read_text())["samples"] if r["row_sha256"]==uid)
    measured=next(r for r in json.loads(a.rays.read_text()) if r["uid"]==uid)
    reviews={r["arm"]:r["review"] for r in map(json.loads,a.reviews.open()) if r["scene"]==sample["scene"] and r["row_index"]==sample["row_index"]}
    if reviews.get("forward")!="yes" or reviews.get("right")!="yes":raise ValueError("Review status changed")
    folder=a.views/f"{sample['scene']}_{sample['row_index']}"
    with np.load(folder/"stay.npz") as zz:
        mask=zz["predicted_mask"];raw=zz["depth"]
    inter=minimum_filter(mask.astype(np.uint8),size=11,mode="constant",cval=1)>0
    y,x=np.nonzero(inter&(raw>5)&np.isfinite(raw))
    ix=np.linspace(0,len(x)-1,min(len(x),1024),dtype=int)
    y,x=y[ix],x[ix];z=raw[y,x]
    rot=Rotation.from_quat(sample["start_rotation"])*Rotation.from_euler("y",-30*original["prefix"][-1]["right_turns"],degrees=True)
    origin=np.array(original["branches"]["stay"]["body_world"])
    a.out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({"font.family":["Noto Sans CJK SC","Noto Serif CJK SC","DejaVu Sans"],"axes.unicode_minus":False})
    fig,axes=plt.subplots(2,3,figsize=(13.3,7.85),gridspec_kw={"height_ratios":[1.1,1]})
    fig.subplots_adjust(left=.035,right=.985,bottom=.112,top=.895,hspace=.19,wspace=.055)
    fig.suptitle("相同站位的两次转向提供了不同的几何证据与目标判断",fontsize=20,fontweight="bold",y=.988)
    fig.text(.5,.933,"DoSbsoo4EAg  ·  起点 36851  ·  目标椅子  ·  实例 199  ·  两次转向的实测平移均为 0 m",ha="center",fontsize=11)
    audit={}
    for j,(arm,title) in enumerate((("stay","原始机位"),("left","原地左转 30°"),("right","原地右转 30°"))):
        b=original["branches"][arm]
        rgb=np.asarray(Image.open(folder/(arm+".png")).convert("RGB"))
        if digest(rgb.tobytes())!=b["rgb_sha256"]:raise ValueError("Evidence RGB changed")
        with np.load(folder/(arm+".npz")) as zz:
            enddepth=zz["depth"];endmask=zz["predicted_mask"]
        phi=30*(b["commands"].count(2)-b["commands"].count(3))
        xx,yy,ax,visible=end_projection(x,y,z,rot,origin,rot*Rotation.from_euler("y",phi,degrees=True),np.array(b["body_world"]))
        valid=visible&(ax>.5)&(ax<=4.75)
        kept=np.zeros(len(x),dtype=bool)
        dd=enddepth[yy[valid],xx[valid]]
        kept[valid]=(dd>.5)&(dd<=4.75)&(np.abs(ax[valid]-dd)<=.1)
        count=int(kept.sum())
        if count!=measured["views"][arm]["depth_agrees_10cm"]:raise ValueError("Ray audit cannot be reproduced")
        upper,lower=axes[:,j]
        for panel in (upper,lower):
            panel.imshow(rgb);panel.set_axis_off()
            if b["detections"]:
                x0,y0,x1,y1=b["detections"][0]["xyxy"]
                panel.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor="#ffba38",linewidth=1.4))
        bx,by,bw,bh=zoom(xx[visible],yy[visible])
        upper.add_patch(Rectangle((bx,by),bw,bh,facecolor="none",edgecolor="white",linewidth=.9,linestyle=(0,(4,3))))
        d=b["detections"][0] if b["detections"] else None
        text=(f"检测 {d['confidence']:.3f}"+("  ·  Qwen 确认" if arm=="right" else "")) if d else "无目标检测框"
        upper.set_title(title+"     "+text,fontsize=12,pad=6)
        lower.scatter(xx[visible],yy[visible],s=4,alpha=.29,c="#c826a0",marker=".",linewidths=0)
        if kept.any():lower.scatter(xx[kept],yy[kept],s=7,alpha=.93,c="#49ffbd",marker=".",linewidths=0)
        lower.set_xlim(bx,bx+bw);lower.set_ylim(by+bh,by)
        lower.set_title(f"原饱和射线获得可靠测距   {count} / {len(x)}",fontsize=11,pad=5)
        audit[arm]=dict(rgb=b["rgb_sha256"],reliable=count,total=len(x),detected=bool(d),
                        review=reviews.get(arm),crop=[float(k) for k in (bx,by,bw,bh)])
    handles=[Line2D([],[],color="#ffba38",lw=2,label="原检测框"),Line2D([],[],color="#c826a0",marker="o",ls="",label="投影到当前视野的原饱和射线"),Line2D([],[],color="#19a876",marker="o",ls="",label="可靠范围内且真实深度与投影相差不超过 0.10 m")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.037),ncol=3,frameon=False,fontsize=10)
    fig.text(.5,.022,"白色虚框为下排放大区域。原方向前进一步也通过既有 Qwen 复核。三幅图均为实际末端帧。",ha="center",fontsize=10,color="#444444")
    fig.savefig(a.out/"chair_yaw.png",dpi=190,facecolor="white")
    plt.close(fig)
    put(a.out/"source.json",dict(uid=uid,panels=audit,forward_review=reviews["forward"],rays_source=digest(a.rays.read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("out","views","rays","reviews"):p.add_argument("--"+n,type=Path,required=True)
    main(p.parse_args())
