"""Plot late risk sets and measured native recurrence for the full 20-scene camera replay."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(a):
    src=json.loads(a.stats.read_bytes())["original20"]
    cases=json.loads(a.native.read_bytes())["rows"]
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.8),gridspec_kw=dict(width_ratios=[1.3,1.05,1.05]))
    plt.subplots_adjust(left=.055,right=.988,bottom=.23,top=.79,wspace=.33)
    teal="#167b70";navy="#2b4966";orange="#d38d38"
    ax=axs[0];starts=[0,50,100,200,300,400];rs=src["late_risks"]
    vals=[rs[str(t)]["at_risk_first_cue"] for t in starts];obs=[rs[str(t)]["new_first_cue"] for t in starts]
    xx=np.arange(len(starts));ax.bar(xx,vals,color="#c7d6df",label="At risk of first cue")
    ax.bar(xx,obs,color=navy,label="First cue observed")
    for x,y in zip(xx,vals):ax.text(x,y+.4,str(y),ha="center",fontsize=10)
    ax.set_xticks(xx,["0–49","50–99","100–199","200–299","300–399","400–499"],rotation=35,ha="right")
    ax.set_ylabel("Episodes");ax.set_ylim(0,23);ax.set_xlabel("Original action interval")
    ax.set_title("A   First cue during exploration",loc="left",fontweight="bold",fontsize=12);ax.legend(frameon=False,fontsize=9)
    ax=axs[1];ss=src["recurrence"]["weak_true_first_per_instance_in_episode"]
    xx=np.arange(3);w=.38
    any_=[ss[str(h)]["any_reobservation"] for h in [1,3,6]];strong=[ss[str(h)]["strong"] for h in [1,3,6]]
    ax.bar(xx-w/2,any_,w,color=navy,label="Any same-instance box");ax.bar(xx+w/2,strong,w,color=teal,label="Same instance, ≥0.80")
    for i in xx:
        for dx,v in [(-w/2,any_[i]),(w/2,strong[i])]:ax.text(i+dx,v+.14,f"{v}/7",ha="center",fontsize=10)
    ax.set_xticks(xx,["1","3","6"]);ax.set_ylim(0,9.5);ax.set_ylabel("First weak legal instances");ax.set_xlabel("Within subsequent native actions")
    ax.set_title("B   Native route re-exposure",loc="left",fontweight="bold",fontsize=12);ax.legend(frameon=False,fontsize=8,loc="upper left")
    ax=axs[2];groups=[[q for q in cases if (q["cue_evaluated_owner"] is not None)==g] for g in (True,False)]
    wins=[sum(x["terminal"]["success"] for x in group) for group in groups]
    false=[sum(x["terminal"]["reason"]=="false_positive" for x in group) for group in groups]
    other=[len(group)-w-f for group,w,f in zip(groups,wins,false)]
    xx=np.arange(2);bottom=np.zeros(2)
    for vv,cc,lab in [(wins,teal,"Native success"),(false,orange,"Logged false positive"),(other,"#acb8c5","No target-class cloud")]:
        ax.bar(xx,vv,.55,bottom=bottom,color=cc,label=lab)
        for j,v in enumerate(vv):
            if v:ax.text(j,bottom[j]+v/2,str(v),ha="center",va="center",color="white" if cc==teal else "#1c2d3e",fontweight="bold")
        bottom+=vv
    ax.set_xticks(xx,["Legal majority\nsource (n=4)","Other source\n(n=7)"]);ax.set_ylim(0,10.5);ax.set_ylabel("Registered late opportunities")
    ax.set_title("C   Original task termination",loc="left",fontweight="bold",fontsize=12);ax.legend(frameon=False,fontsize=8,loc="upper left")
    for ax in axs:
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",color="#e1e5e9",linewidth=.7);ax.set_axisbelow(True)
    fig.suptitle("Historical HM3Dv1 trajectories   |   20 physical scenes, 4,247 original actions",x=.055,ha="left",fontsize=16,fontweight="bold")
    fig.text(.055,.048,"Panel A counts episodes still searching without a prior cue. Panel B includes detections in the next actual actions, even after entering navigation. Panel C uses native task results.",fontsize=9,color="#33475b")
    with a.out.open("xb") as f:fig.savefig(f,dpi=170,format="png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("stats","native","out"):p.add_argument(k,type=Path)
    main(p.parse_args())
