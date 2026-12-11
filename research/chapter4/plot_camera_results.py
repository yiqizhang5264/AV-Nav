"""Render paired camera evidence and comparison counts directly from immutable result tables."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from source_pair import digest,save


def run(data,out):
    named=("fit288_motion_ceiling.json","dev60_motion_ceiling.json","prospective407_motion_ceiling.json",
           "prospective40701/evaluation.json","historical_handoff01/summary.json")
    files=[data/k for k in named]
    tables=[json.loads(p.read_text()) for p in files]
    out.mkdir(parents=True,exist_ok=False)
    save(out/"figure_sources.json",dict(source_sha={n:digest(p) for n,p in zip(named,files)},
                                       script_sha=digest(Path(__file__))))
    plt.rcParams.update({"font.size":10,"axes.spines.right":False,"axes.spines.top":False,
                         "axes.titleweight":"bold","figure.dpi":120,"axes.axisbelow":True})
    fig,axes=plt.subplots(1,2,figsize=(10.3,4.8),layout="constrained",width_ratios=[1.2,1.0])
    colors=["#9fb8c6","#45818e","#264457"]
    x=np.arange(3)
    ax=axes[0]
    for i,(group,label) in enumerate((("stay_forward","Stay / one forward"),("self_centered_approach","+ longer forward"),
                                       ("any","All 14 poses"))):
        hs=[z["counts"][group] for z in tables[:3]]
        bars=ax.bar(x+(i-1)*.24,hs,width=.23,color=colors[i],label=label)
        ax.bar_label(bars,padding=2,fontsize=9)
    ax.set_xticks(x,["Fit\n288 starts","Development\n60 starts","New starts\n407 starts"])
    ax.set_ylim(0,22);ax.set_ylabel("Starts with same-instance confirmation")
    ax.set_title("A   Best observed pose in each pool",loc="left")
    ax.legend(frameon=False,loc="upper left",fontsize=8)
    ax.grid(axis="y",alpha=.23)
    ax=axes[1]
    t=tables[3]["summary"]["verified_and_source_verdict"]["endpoints"]
    x=np.arange(2)
    for i,(arm,label) in enumerate((("reference","Simple control"),("selected","Frozen selector"))):
        bars=ax.bar(x+(i-.5)*.32,[t[arm][k] for k in ("same_legal","zero_overlap")],width=.30,color=colors[i*2],label=label)
        ax.bar_label(bars,padding=2)
    ax.set_xticks(x,["Same legal\ninstance","Zero legal-mask\noverlap"])
    ax.set_ylim(0,18);ax.set_ylabel("Accepted views, 407 registered starts")
    ax.set_title("B   Executed preselected action",loc="left")
    ax.legend(frameon=False,fontsize=8)
    ax.grid(axis="y",alpha=.23)
    fig.savefig(out/"camera_choices.png",dpi=220)
    plt.close(fig)
    ctr={(r["group"],r["axis"]):r["counts"] for r in tables[4]["counts"] if r["field"]=="first"}
    groups=["map_post_true","map_post_false","no_print","not_observed"]
    fig,ax=plt.subplots(figsize=(8.8,3.8),layout="constrained")
    y=np.arange(len(groups))
    success=np.array([ctr[g,"success"]["episodes"] for g in groups])
    failed=np.array([ctr[g,"failure"]["episodes"] for g in groups])
    widths=success/(success+failed)
    ax.barh(y,widths,color=colors[1],label="Original success")
    ax.barh(y,1-widths,left=widths,color="#ded5ca",label="Original failure")
    for i,(a,b) in enumerate(zip(success,failed)):
        ax.text(1.02,i,f"{a:,} / {b:,}",va="center",fontsize=9)
    ax.set_xlim(0,1.23);ax.set_xticks([0,.25,.5,.75,1],["0","25","50","75","100"])
    ax.set_xlabel("Within-group share (%)     ·     Counts at right: success / failure")
    ax.set_yticks(y,["Cloud reported present","Cloud reported empty","No post-update print","No accepted-mask marker"])
    ax.invert_yaxis();ax.set_title("Original 2,000 episodes by first observed accepted-mask write",loc="left")
    ax.legend(frameon=False,bbox_to_anchor=(0,-.23),loc="upper left",ncol=2)
    fig.savefig(out/"historical_cloud_outcomes.png",dpi=220)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();run(args.data,args.out)
