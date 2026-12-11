"""Test dependence of an actual positive contour verdict on pixels inside its proposed object."""
import argparse
from collections import Counter,defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from source_or_forward_review import ALIASES,DEPLOYED
from source_pair import digest,save


def sha(data):
    return hashlib.sha256(data).hexdigest()


def translated(mask):
    y,x=np.where(mask)
    if not len(y):return None
    h,w=mask.shape
    xmin,xmax,ymin,ymax=x.min(),x.max(),y.min(),y.max()
    # The sham has the same number of pixels and silhouette. Its displacement
    # uses the nearest disjoint feasible box on a deterministic camera grid.
    dx_candidates={0,-xmin,w-1-xmax,-(xmax-xmin+1),xmax-xmin+1}
    dy_candidates={0,-ymin,h-1-ymax,-(ymax-ymin+1),ymax-ymin+1}
    dx_candidates.update(range(-int(xmin),int(w-xmax),32))
    dy_candidates.update(range(-int(ymin),int(h-ymax),32))
    offsets=sorted(((int(dx),int(dy)) for dx in dx_candidates for dy in dy_candidates
                    if xmin+dx>=0 and ymin+dy>=0 and xmax+dx<w and ymax+dy<h and (dx or dy)),
                   key=lambda v:(v[0]**2+v[1]**2,v[1],v[0]))
    # Area overlap is a pure mask computation. It never consults scene labels.
    mask8=mask.astype(np.uint8)
    patch=mask8[ymin:ymax+1,xmin:xmax+1]
    overlap=cv2.matchTemplate(mask8,patch,cv2.TM_CCORR)
    for dx,dy in offsets:
        if overlap[ymin+dy,xmin+dx]<.5 and not mask[y+dy,x+dx].any():
            out=np.zeros_like(mask);out[y+dy,x+dx]=True
            return out,[dx,dy]
    return None


def interventions(rgb,mask):
    m=mask.astype(bool)
    if not m.any():return {},{}
    ring=cv2.dilate(m.astype(np.uint8),np.ones((15,15),np.uint8)).astype(bool)&~m
    if not ring.any():return {},{}
    fill=np.rint(np.median(rgb[ring],axis=0)).astype(np.uint8)
    shifted=translated(m)
    erased=rgb.copy();erased[m]=fill
    images={"intact":rgb,"erase_candidate":erased}
    meta=dict(mask_pixels=int(m.sum()),ring_pixels=int(ring.sum()),fill_rgb=fill.tolist(),sham_shift=None)
    if shifted is not None:
        sham,offset=shifted
        if int(sham.sum())!=int(m.sum()) or (m&sham).any():raise ValueError("Invalid sham region")
        image=rgb.copy();image[sham]=fill;images["erase_sham"]=image;meta["sham_shift"]=offset
    return images,meta


def issue(rgb,mask,alias,reviewer,tx,seeded,output):
    contours,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    contour=cv2.drawContours(rgb.copy(),contours,-1,(255,0,0),2)
    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=seeded(tx,173)))
    reviewer.detection_refinement(contour,alias)
    result=dict(tx.last,query_input_sha=sha(contour.tobytes()),seed=173)
    # NativeTransport binds the text, JPEG, model revision and seed to the response.
    raw=json.loads((output/"requests"/(result["request_sha256"]+".json")).read_text())
    if raw["jpeg_sha256"]!=result["jpeg_sha256"] or raw["prompt_sha256"]!=result["prompt_sha256"]:
        raise ValueError("Request archive does not match the intervention")
    return result


def run(a):
    a.out.mkdir(exist_ok=True,parents=True)
    g=(a.out/"worker.lock").open("a");fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for key in ("requests","rows"):(a.out/key).mkdir(exist_ok=True)
    hist=json.loads((a.replay/"plan.json").read_text())
    commit=subprocess.check_output(["git","-C",str(a.library),"rev-parse","HEAD"],text=True).strip()
    if not commit.startswith("b93fcea"):raise ValueError("Verifier checkout changed")
    sys.path.insert(0,str(a.library))
    from expanded_reviews import HELPER_SHA,NativeTransport,load_helper
    from view_seed_stability import SeededTransport
    helper=load_helper(a.helper,"specificity_verifier",HELPER_SHA)
    reviewer,parser=helper.native(DEPLOYED)
    reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    tx=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",a.out/"requests",
        [a.reviews/"requests"],a.runs/"ch4_20261211_split/offline_qwen_serial.lock",False)
    spec=a.out/"design.json"
    protocol=dict(code=digest(Path(__file__)),physical=digest(a.cameras/"design.json"),historical=digest(a.replay/"plan.json"),
        enroll="Every eligible uniquely bound near/paired nonempty source from the registered physical camera census. No selection by origin outcome, legal pixels or effect.",
        conditions=["original measured red-contour review","same contour after filling proposed-object pixels with median RGB of 7px surrounding ring",
                    "same contour and same fill on disjoint translated silhouette, nearest feasible deterministic grid location, or explicitly unmatched"],
        signature="Original and sham both yes; erased candidate explicitly no. This tests local pixel dependence, not truth. Correlated background, inferable silhouette and artificial mask boundaries remain. Only ternaries matching the original serialized request are included.",
        outcomes="All attempted, unpaired sham, original redetection and original verdict drift; strict matched versus zero-overlap, conditional lawful STOP with/without positive signature; abstentions recorded. No treatment terminal efficacy.")
    if not spec.exists():save(spec,protocol)
    if json.loads(spec.read_text())!=protocol:raise ValueError("Changed image intervention")
    counts=defaultdict(Counter)
    for i,c in enumerate(hist["cases"]):
        uid=c["uid"];name=f"{i:03d}_{uid.replace(':','_')}.json"
        dest=a.out/"rows"/name
        raw=a.cameras/name
        while not raw.exists():time.sleep(5)
        row=json.loads(raw.read_text())
        result=dict(uid=uid,source=digest(raw),group=row["group"],selection=row["selection"],verdicts={})
        if row["selection"]=="test" and not dest.exists():
            folder=a.cameras/uid.replace(":","_")
            b=row["branches"]["stay"]
            rgb=cv2.cvtColor(cv2.imread(str(folder/"stay.png")),cv2.COLOR_BGR2RGB)
            if sha(rgb.tobytes())!=b["rgb_sha256"]:raise ValueError("Changed physical camera")
            with np.load(folder/"stay.npz",allow_pickle=False) as f:mask=f["predicted_mask"].astype(np.uint8)
            images,meta=interventions(rgb,mask)
            result["image_intervention"]=meta
            baseline=a.reviews/"calls"/(uid.replace(":","_")+"_stay.json")
            while not baseline.is_file():time.sleep(3)
            base=json.loads(baseline.read_text())
            if sha(mask.tobytes())!=base["mask_sha256"] or b["rgb_sha256"]!=base["rgb_sha256"]:
                raise ValueError("Source mask or photo mismatch")
            for kind,x in images.items():
                q=issue(x,mask,ALIASES[row["category"]],reviewer,tx,SeededTransport,a.out)
                if kind=="intact" and q["request_sha256"]!=base["request_sha256"]:raise ValueError("Native intact prompt changed")
                result["verdicts"][kind]=q
            judgments={k:v["parsed"] if v["parse_ok"] else "abstain" for k,v in result["verdicts"].items()}
            result["judgments"]=judgments
            result["signature"]=(judgments.get("intact")=="yes" and judgments.get("erase_sham")=="yes" and judgments.get("erase_candidate")=="no")
        if dest.exists():
            saved=json.loads(dest.read_text())
            if saved["source"]!=result["source"]:raise ValueError("Changed enrolled source")
            result=saved
        else:save(dest,result)
        if row["selection"]!="test":continue
        det=row["branches"]["stay"]["detections"][0]
        iou=max((q["iou"] for q in det["legal"]),default=None)
        label="matched" if iou is not None and iou>=.5 else "zero" if iou==0 and row["complete_legal_map"] else "partial_or_unknown"
        judgments=result.get("judgments",{})
        conf="|".join(judgments.get(k,"unavailable") for k in ("intact","erase_candidate","erase_sham"))
        counts[row["group"]+"/mask_and_responses"][label+"/"+conf]+=1
        if row["group"]=="empty":
            local=json.loads((a.conditional/name).read_text())
            if local["status"] in ("conditional_stop","conditional_budget"):
                for method,accept in (("any_intact_yes",judgments.get("intact")=="yes"),
                                      ("candidate_specific",result.get("signature",False))):
                    base=int(local["original_success"]);hyp=int(local["success"]) if accept else base
                    counts["local/"+method][str(base)+"->"+str(hyp)]+=1
                    counts["selected/"+method][str(bool(accept))+"/"+label]+=1
    save(a.out/"summary.json",dict(registered=len(hist["cases"]),counts=counts,protocol=digest(spec)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","replay","cameras","reviews","conditional","library","helper","out"):
        p.add_argument(name,type=Path)
    run(p.parse_args())
