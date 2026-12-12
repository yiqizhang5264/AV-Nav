"""Show the source pixels and projected voxel centres for representative real matched masks."""
import argparse
import csv
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from review_reuse_cameras import rotation
from source_pair import ROOT,digest,save
from summarize_review_transfer import GROUPS


def run(base,out):
    src=base/"voxel_contour_footprint01"
    rows=[r for r in json.loads((src/"rows.json").read_text())
          if r["frame"]=="unreviewed_write" and r["role"]=="matched" and r["raw_pixels"]>0]
    key=lambda r:float(np.mean(r["out"]["0.25"]["phase_rates"]))
    ordered=sorted(rows,key=lambda r:(key(r),r["uid"]))
    chosen=[ordered[round((len(ordered)-1)*p)] for p in (.5,.9)]
    with (ROOT/"data/episode_master_index.csv").open(encoding="utf-8-sig",newline="") as f:
        master={q["episode_uid"]:q for q in csv.DictReader(f)}
    out.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(2,3,figsize=(12.4,7.4))
    fig.subplots_adjust(left=.045,right=.987,top=.85,bottom=.12,hspace=.36,wspace=.08)
    fig.suptitle("Where do measured object pixels land after voxelization?",x=.045,y=.965,ha="left",fontsize=19,weight="bold")
    fig.text(.045,.907,"Two matched target masks, selected at the median and 90th percentile of the 25 cm footprint error.",
             fontsize=10.5,color="#394b52")
    f=320/np.tan(np.deg2rad(79/2))
    for row_idx,row in enumerate(chosen):
        reg,cam,_,_=GROUPS[row["cohort"]]
        pool=json.loads((base/reg/"physical_registration.json").read_text())["rows"]
        uid=row["uid"];i=next(i for i,q in enumerate(pool) if q["uid"]==uid)
        a=json.loads((base/cam/f"{i:03d}_{uid.replace(':','_')}.json").read_text())
        arm=row["frame"];folder=base/cam/uid.replace(":","_")
        frame=a["branches"][arm];rgb=cv2.cvtColor(cv2.imread(str(folder/(arm+".png"))),cv2.COLOR_BGR2RGB)
        with np.load(folder/(arm+".npz")) as z:mask=z["predicted_mask"].astype(bool);d=z["depth"]
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        overlay=cv2.drawContours(rgb.copy(),contours,-1,(32,230,206),2)
        axes[row_idx,0].imshow(overlay)
        axes[row_idx,0].set_title(f"{uid}   |   {a['category']}   |   t{frame['t']}",loc="left",fontsize=10)
        y,x=np.where(mask & np.isfinite(d)&(d>.5)&(d<5))
        ix=np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int);x,y=x[ix],y[ix];z=d[y,x]
        rc=rotation(frame["rotation"]);eye=np.asarray(frame["position"])
        start=np.asarray(json.loads(master[uid]["start_position_json"]))
        quat=json.loads(master[uid]["start_rotation_json"]);rs=rotation([quat[3],*quat[:3]])
        points=np.stack(((x-320)*z/f,(240-y)*z/f,-z),axis=1)@rc.T+eye
        my,mx=np.where(mask);cx=(mx.min()+mx.max())/2;cy=(my.min()+my.max())/2
        half=max((mx.max()-mx.min())/2,(my.max()-my.min())/2,35)*1.4
        xlo,xhi=max(-.5,cx-half),min(639.5,cx+half)
        ylo,yhi=max(-.5,cy-half),min(479.5,cy+half)
        for ax,width in zip(axes[row_idx,1:],(.05,.25)):
            centre=np.floor((points-start)@rs/width+.5)*width
            coords=(centre@rs.T+start-eye)@rc
            u=np.trunc(320-f*coords[:,0]/coords[:,2]).astype(int)
            v=np.trunc(240+f*coords[:,1]/coords[:,2]).astype(int)
            valid=(coords[:,2]<0)&(coords[:,2]>-5)&(u>=0)&(u<640)&(v>=0)&(v<480)
            hit=valid & mask[v.clip(0,479),u.clip(0,639)]
            actual=float(np.mean(~hit));expected=row["out"][str(width)]["phase_rates"][0]
            if abs(actual-expected)>1e-12:raise ValueError("Figure does not reproduce numerical result")
            ax.imshow(overlay)
            for mask_plot,color in ((hit,"#94fff1"),(valid&~hit,"#ff5a32")):
                uv=np.unique(np.column_stack((u[mask_plot],v[mask_plot])),axis=0)
                if len(uv):ax.scatter(uv[:,0],uv[:,1],s=8,color=color,linewidths=.15,edgecolors="black")
            ax.set_xlim(xlo,xhi);ax.set_ylim(yhi,ylo);ax.set_aspect("equal")
            ax.set_title(f"{width*100:g} cm   |   {actual:.1%} of rays outside",fontsize=10,loc="left")
    for ax in axes.ravel():ax.axis("off")
    fig.text(.045,.065,"Cyan outline: predicted mask matched to a legal instance.  Mint dots: projected centres inside.  Orange dots: outside.",
             fontsize=9.5,color="#30454c")
    fig.text(.045,.035,"Zoomed panels use the same crop. Repeated projections are drawn once; percentages count measured source rays. One fixed grid phase shown.",
             fontsize=9.1,color="#30454c")
    dest=out/"voxel_contour_footprint.png"
    fig.savefig(dest,dpi=155,bbox_inches="tight",pad_inches=.18);plt.close(fig)
    save(out/"source.json",dict(code=digest(Path(__file__)),rows=digest(src/"rows.json"),figure=digest(dest),
                                 selected=[r["uid"] for r in chosen],quantiles=[.5,.9],eligible=len(rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.base,a.out)
