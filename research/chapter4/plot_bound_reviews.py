"""Show only archival verifier calls whose reconstructed request hash matches the rendered object."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def points(path):
    data=json.loads(path.read_bytes())
    out=[]
    for row in data["records"]:
        for b in row["boxes"]:
            if not any(b["request_match"]):continue
            q=max(b["legal"],key=lambda x:x["mask_iou"])
            out.append((row["t"],b["native"]["score"],q["mask_iou"],b["native"]["original_review"],
                        row["history_draws"][0]["request"]))
    return out


def plot(a):
    fig,axes=plt.subplots(2,1,figsize=(9,5),sharey=True,constrained_layout=True)
    for ax,path,arm in zip(axes,[a.active,a.direct],["Active re-observation","Direct approach"]):
        seq=points(path)
        ax.set_title(arm,loc="left",fontsize=11,fontweight="bold")
        for t,score,iou,verdict,request in seq:
            color="#1c6e5c" if verdict=="accept" else "#b54c2b"
            ax.plot([t,t],[score,iou],color="#888888",lw=.8,zorder=1)
            ax.scatter(t,score,facecolor="white",edgecolor=color,marker="s",s=39,zorder=3)
            ax.scatter(t,iou,facecolor=color,edgecolor=color,marker="o",s=24,zorder=3)
        ax.set(ylim=(-.06,1.1),ylabel="Score or mask IoU")
        ax.grid(axis="y",color="#dddddd",lw=.7,zorder=0)
        ax.spines[["top","right"]].set_visible(False)
        if arm.startswith("Active"):
            groups={}
            for t,_,_,_,req in seq:groups.setdefault(req,[]).append(t)
            reps=max(groups.values(),key=len)
            ax.axvspan(min(reps)-.5,max(reps)+.5,color="#fde6d7",alpha=.65,zorder=0)
            ax.text(sum([min(reps),max(reps)])/2,.22,f"{len(reps)} identical requests",ha="center",fontsize=9)
        ax.set_xlabel("Actual policy step")
    handles=[Line2D([],[],marker="s",lw=0,mfc="white",mec="#555555",label="YOLO score"),
             Line2D([],[],marker="o",lw=0,color="#555555",label="SAM IoU to a legal bed"),
             Line2D([],[],lw=2,color="#b54c2b",label="Qwen rejected"),
             Line2D([],[],lw=2,color="#1c6e5c",label="Qwen accepted")]
    fig.legend(handles=handles,ncol=4,loc="lower center",bbox_to_anchor=(.51,-.065),frameon=False,fontsize=9)
    if a.out.exists():raise FileExistsError(a.out)
    fig.savefig(a.out,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("active",type=Path);p.add_argument("direct",type=Path);p.add_argument("out",type=Path)
    plot(p.parse_args())
