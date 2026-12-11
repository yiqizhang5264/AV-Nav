"""Measure the actual surfaces under each reproduced mask from a natural camera intervention."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import time

import cv2
import numpy as np
from bind_continuation_views import read,lines,tensor_sha
from near_view_forks import common
from replay_handoff_landmarks import mask_outcome
from source_pair import digest,save


def inspect(registered,src,ep,asset,eligible,modules,out,gpu,illustrate):
    import yaml
    lib,service,native=modules
    h,v=lib.h,lib.v
    cfg=yaml.safe_load((src/"hydra/.hydra/config.yaml").read_text())["habitat"]["task"]["actions"]
    tilt={4:cfg["look_up"]["tilt_angle"],5:-cfg["look_down"]["tilt_angle"]}
    seq=lines(src/"prefix.jsonl")
    if digest(src/"prefix.jsonl")!=registered["prefix_sha"]:raise ValueError("Changed actual trajectory")
    sim=v.build_sim(asset,gpu,policy_mesh=True)
    try:
        agent=sim.get_agent(0)
        v.set_start(agent,ep)
        table=v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
        rows={}
        pitch=0
        for t,act in enumerate(seq):
            if str(t) in registered["paired"]:
                z=registered["paired"][str(t)]
                if z["rgb_bound"] and z["normalized_depth_bit_equal"] and z["detections"]:
                    sensor=sim.get_sensor_observations()
                    raw=sensor["depth"]
                    rgb=v.rgb_only(sensor)
                    if tensor_sha(rgb[None,...])!=z["pre_sha"]["rgb"] or tensor_sha(((raw.clip(.5,5.)-.5)/4.5)[None,...,None])!=z["pre_sha"]["depth"]:
                        raise ValueError("Repeated sensor mismatch")
                    enc=v.wire.image_to_str(rgb,quality=90)
                    proposals=[]
                    for i,box in enumerate(z["detections"]):
                        if i>0 and box["native_verdict"] is None:continue
                        mask=service.mask(enc,box,raw.shape).astype("uint8")
                        if mask.sum()!=box["mask_pixels"]:raise ValueError("Reproduced mask area changed")
                        info=mask_outcome(dict(depth=raw,semantic=sensor["sem"]),mask,eligible,table,native,
                                          registered["native"]["category"],pitch==0)
                        previous={q["id"]:q for q in box["truth"]}
                        if any(vv["iou"]!=previous[vv["instance"]]["iou"] for vv in info["legal"]):
                            raise ValueError("Native mask no longer matches archived per-instance score")
                        proposals.append(dict(index=i,review=box["native_verdict"],confidence=box["confidence"],
                            mask_sha=v.sha(mask.tobytes()),bbox=box["xyxy"],**info))
                        if illustrate and i==0:
                            folder=out/"frames"/str(t)
                            folder.mkdir(parents=True,exist_ok=True)
                            cv2.imwrite(str(folder/"rgb.png"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                            sid=max(box["truth"],key=lambda q:q["iou"])["id"]
                            np.savez_compressed(folder/"overlay.npz",mask=mask,id=np.array(sid),surface=sensor["sem"]==sid)
                    rows[t]=proposals
            h.actuate(agent,act["action"],tilt)
            pitch+=tilt.get(act["action"],0)
        return rows
    finally:sim.close()


def render(arm,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    frames=out/"frames"
    rendered=[]
    with np.load(frames/"0/overlay.npz",allow_pickle=False) as start:
        original=int(start["id"])
    for t in (0,1,2,7):
        folder=frames/str(t)
        rgb=cv2.cvtColor(cv2.imread(str(folder/"rgb.png")),cv2.COLOR_BGR2RGB)
        with np.load(folder/"overlay.npz",allow_pickle=False) as z:
            if int(z["id"])!=original:raise ValueError("Panel mixes goal instances")
            mask=z["mask"].astype(bool);legal=z["surface"]
        entry=arm[str(t)][0]
        goal=next(x for x in entry["legal"] if x["instance"]==original)
        rendered.append((t,rgb,mask,legal,goal,entry))
    fig,axs=plt.subplots(2,4,figsize=(14,6.8))
    for col,(t,rgb,mask,legal,goal,entry) in enumerate(rendered):
        h,w=mask.shape
        y,x=np.where(mask|legal)
        pad=16
        xlim=[max(0,x.min()-pad),min(w-1,x.max()+pad)]
        ylim=[min(h-1,y.max()+pad),max(0,y.min()-pad)]
        for k,ax in enumerate(axs[:,col]):
            ax.imshow(rgb)
            ax.contour(legal.astype(float),levels=[.5],colors=["#00ffff"],linewidths=1.75)
            ax.contour(mask.astype(float),levels=[.5],colors=["#ff4d05"],linewidths=1.45,linestyles="dashed")
            if k:
                ax.set_xlim(*xlim);ax.set_ylim(*ylim)
            ax.set_xticks([]);ax.set_yticks([])
        verdict="accepted" if entry["review"]=="accept" else "no new review"
        axs[0,col].set_title(f"t = {t}  |  score {entry['confidence']:.3f}",fontweight="bold")
        axs[1,col].set_xlabel(f"IoU {goal['iou']:.3f}  |  mask purity {goal['purity']:.1%}\n{verdict}",fontsize=11)
    fig.suptitle("What the policy saw along the right-side camera motion",fontweight="bold",fontsize=17)
    fig.legend(handles=[Line2D([0],[0],color="#00858a",lw=3,label=f"Legal bed instance {original}"),
                        Line2D([0],[0],color="#ff4d05",lw=2,ls="--",label="Deployed detector and SAM mask")],
               loc="upper center",bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
    fig.subplots_adjust(left=.012,right=.99,top=.83,bottom=.10,wspace=.045,hspace=.07)
    fig.savefig(out/"intermediate_bed_observations.png",dpi=140,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    g=(a.out/"worker.lock").open("a");fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=read(a.study/"plan.json")
    protocol=read(a.source/"protocol.json")
    row,=[q for q in protocol["samples"] if q["uid"]==plan["uid"]]
    asset,=[q for q in read(a.manifest)["inventory"] if q["scene"]==row["scene"]]
    with gzip.open(row["source"],"rt") as f:ep=json.load(f)["episodes"][row["row_index"]]
    modules=common(a)
    if not (a.out/"design.json").exists():save(a.out/"design.json",dict(trace_sha=digest(a.study/"plan.json"),
        binding_sha=digest(a.bound/"protocol.json"),code=digest(Path(__file__)),
        scope="For every bound scheduled intermediate/actual review/terminal with a box, reconstruct strongest and native-reviewed contours, surface majority and three-seed spatial return from an empty map. Never attribute the latter to the original accumulated navigation map. The illustrative branch uses four points along a registered diagnostic motion."))
    for arm in plan["schedule"]:
        output=a.out/(arm+".json")
        if not output.exists():
            f=a.bound/(arm+".json")
            while not f.exists():time.sleep(6)
            bound=read(f)
            src=Path(bound["native"]["record"])
            ids=bound["paired"]["0"]["legal_semantic_ids"]
            while True:
                if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:
                    time.sleep(5)
                    continue
                with a.renderer_lock.open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if a.renderer_lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(a.gpu)<6144:continue
                    result=inspect(bound,src,ep,asset,ids,modules,a.out,a.gpu,arm==a.figure_arm)
                break
            save(output,result)
        if arm==a.figure_arm and not (a.out/"intermediate_bed_observations.png").exists():
            render(read(output),a.out)
    save(a.out/"complete.json",dict(arms=list(plan["schedule"]),figure_sha=digest(a.out/"intermediate_bed_observations.png")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("study","source","manifest","library","renderer_lock","bound","out"):p.add_argument(n,type=Path)
    p.add_argument("--gpu",type=int,default=2);p.add_argument("--figure-arm",required=True)
    main(p.parse_args())
