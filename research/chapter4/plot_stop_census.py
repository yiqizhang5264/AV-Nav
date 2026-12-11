"""Plot verified STOP opportunities and matched recoveries/regressions from the original trajectories."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from source_pair import digest, save


def run(source, out):
    d = json.loads(source.read_text())
    if d["bound"] != 2000 or d["logged_eligibility_disagreements"] != 0:
        raise ValueError("Unbound census")
    out.mkdir(parents=True, exist_ok=False)
    labels = [
        ("not_on_original_route", "No legal STOP pose on route"),
        ("neither_fresh_review_nor_navigate", "Legal pose, neither signal"),
        ("navigate_only", "Legal pose, approach only"),
        ("fresh_review_only", "Legal pose, fresh review only"),
        ("both_fresh_review_and_navigate", "Legal pose, both signals*"),
    ]
    rules = [
        ("first_accepted_mask", "First accepted mask"),
        ("first_navigate", "First target approach"),
        ("first_empty_accepted_mask", "Accepted mask, empty map"),
        ("oracle_legal_and_fresh_accept", "Oracle + fresh acceptance"),
        ("oracle_legal_at_first_or_later_navigate", "Oracle + target approach"),
        ("oracle_legal", "Oracle at any legal pose"),
    ]
    fig, (ax,bx) = plt.subplots(1,2,figsize=(13.9,5.4))
    fig.subplots_adjust(left=.195,right=.98,top=.80,bottom=.19,wspace=.89)
    fig.suptitle("What can changing only the STOP time recover?",x=.05,y=.96,ha="left",
                 weight="bold",fontsize=18,color="#17252b")
    fig.text(.05,.875,"2,000 original HM3Dv1 trajectories  |  1,290 successes and 710 failures  |  official Habitat Success and SPL",
             fontsize=10.5,color="#354950")
    counts=[d["partitions_by_original_success"].get("0/"+k,0) for k,_ in labels]
    if sum(counts)!=710:
        raise ValueError("Incomplete failure partition")
    bars=ax.barh(np.arange(5),counts,height=.59,color=["#94a3a9"]+["#317786"]*4)
    ax.set(yticks=np.arange(5),yticklabels=[s for _,s in labels],xlim=(0,640),xlabel="Original failures (episodes)")
    ax.invert_yaxis()
    ax.set_title("Where on the original route?",loc="left",fontsize=12.5,weight="bold",pad=13)
    ax.bar_label(bars,labels=[str(n) for n in counts],padding=4,fontsize=10)
    # A categorical dot plot with a log(1+count) coordinate keeps zero and both scales readable.
    for i,(key,label) in enumerate(rules):
        z=d["raw_counts"][key]
        for count,off,color,mark in ((z.get("0->1",0),-.13,"#117766","o"),(z.get("1->0",0),.13,"#ad5327","s")):
            x=np.log10(1+count)
            bx.scatter(x,i+off,s=39,c=color,marker=mark,zorder=3)
            bx.annotate(str(count),(x,i+off),xytext=(5,0),textcoords="offset points",va="center",fontsize=9,color=color)
    ticks=[0,1,10,100,1000]
    bx.set(yticks=np.arange(len(rules)),yticklabels=[s for _,s in rules],xticks=np.log10(1+np.asarray(ticks)),
           xticklabels=list(map(str,ticks)),xlim=(-.13,3.67),ylim=(5.5,-.5),xlabel="Episodes (logarithmic spacing)")
    bx.set_title("If STOP replaces the action",loc="left",fontsize=12.5,weight="bold",pad=13)
    bx.axhline(2.5,color="#9aa8ae",lw=.9,ls="--")
    bx.scatter([],[],s=34,c="#117766",marker="o",label="Failure recovered")
    bx.scatter([],[],s=34,c="#ad5327",marker="s",label="Success lost")
    bx.legend(loc="upper right",bbox_to_anchor=(1.1,1.20),frameon=False,ncol=2,fontsize=8.5)
    for a in (ax,bx):
        a.set_axisbelow(True)
        a.grid(axis="x",color="#dbe2e4",lw=.7)
        a.spines[["top","right","left"]].set_visible(False)
        a.tick_params(axis="y",length=0,labelsize=9.5)
    fig.text(.05,.056,"* Both signals occurred at legal times in the episode; they need not coincide at the same step.",
             fontsize=9.5,color="#354950")
    fig.text(.05,.018,"Oracle rows use simulator truth. Untriggered episodes retain their original terminal outcome.",
             fontsize=9.5,color="#354950")
    fig.savefig(out/"original_stop_census.png",dpi=160,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)
    save(out/"source.json",dict(summary=digest(source),code=digest(Path(__file__)),figure=digest(out/"original_stop_census.png")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run(args.source,args.out)
