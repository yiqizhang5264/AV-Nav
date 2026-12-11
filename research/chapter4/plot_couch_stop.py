"""Render the original couch and two measured retreats with physical-instance and STOP outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from source_pair import digest,save


def run(views,reviews,stop,out):
    name="072_p53SfW6mjZe_42.json"
    case=json.loads((views/name).read_text());q=json.loads((reviews/"rows"/name).read_text())
    oracle=json.loads((stop/name).read_text())
    if not oracle["original_registration"] or q["camera_sha"]!=digest(views/name):raise ValueError("Unbound episode")
    fig,axs=plt.subplots(1,3,figsize=(13,5.1))
    for ax,arm,title in zip(axs,("stay","retreat2","retreat4"),("Original camera, t = 262","Retreat 0.50 m and aim","Retreat 1.00 m and aim")):
        b=case["branches"][arm];meas=q["measured"][arm];det=b["detections"][0]
        fr=views/"p53SfW6mjZe_42"
        rgb=cv2.cvtColor(cv2.imread(str(fr/(arm+".png"))),cv2.COLOR_BGR2RGB)
        if hashlib.sha256(rgb.tobytes()).hexdigest()!=b["rgb_sha256"]:raise ValueError("Image changed")
        with np.load(fr/(arm+".npz"),allow_pickle=False) as f:mask=f["predicted_mask"].astype(bool)
        stop_at=oracle["stops"]["source_stop" if arm=="stay" else arm]
        sid=meas["source_id"];target,=[g for g in det["legal"] if g["instance"]==sid]
        ax.imshow(rgb);ax.contour(mask.astype(float),levels=[.5],colors=["#ffb41a"],linewidths=1.5)
        ax.set_title(title,fontsize=13,fontweight="bold",pad=9)
        ax.set_xticks([]);ax.set_yticks([])
        reason=det["trials"][0]["native"]["reason"]
        status="Point on couch 561" if meas["same_legal_point"] else ("Near gate: no point" if reason=="non_toilet_near" else reason)
        outcome="success" if stop_at["success"] else "failure"
        ax.set_xlabel(f'{meas["actions"]} observation actions   |   YOLO {det["confidence"]:.3f}\n'
                      f'Mask IoU {target["iou"]:.3f}   |   Qwen {"yes" if meas["accepted"] else "no"}\n'
                      f'{status}\nSTOP here: {outcome}  ({stop_at["distance_to_goal"]:.3f} m)',fontsize=11,labelpad=10)
    fig.suptitle("One couch, three real observations, two different decisions",fontsize=17,fontweight="bold",y=.98)
    fig.text(.5,.914,"Orange outline: deployed SAM mask. STOP distance is measured to the nearest official goal viewpoint.",ha="center",fontsize=11)
    fig.subplots_adjust(left=.012,right=.988,wspace=.045,top=.835,bottom=.22)
    out.mkdir(exist_ok=False,parents=True)
    fig.savefig(out/"couch_observation_and_stop.png",dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    save(out/"source.json",dict(episode=case["uid"],t=case["source_t"],camera_sha=digest(views/name),
            reviews=digest(reviews/"rows"/name),oracle=digest(stop/name),figure=digest(out/"couch_observation_and_stop.png")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("views","reviews","stop","out"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.views,a.reviews,a.stop,a.out)
