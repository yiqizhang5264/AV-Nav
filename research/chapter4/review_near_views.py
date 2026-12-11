"""Review reached historical fork cameras and quantify measured, navigable target evidence."""
import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from source_pair import digest, save
from source_or_forward_review import ALIASES, DEPLOYED


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_call(helper, capture_type, seeded, reviewer, trace, src, requests):
    if trace["status"] not in ("reviewed","empty_mask"):
        return
    arm=trace["arm"]
    rgb=cv2.cvtColor(cv2.imread(str(src/(arm+".png"))),cv2.COLOR_BGR2RGB)
    with np.load(src/(arm+".npz"),allow_pickle=False) as f:
        mask=f["predicted_mask"].astype(np.uint8)
    if sha(rgb.tobytes())!=trace["rgb_sha256"] or sha(mask.tobytes())!=trace["mask_sha256"]:
        raise ValueError("Verifier source pixels differ")
    if not mask.any():
        if trace["status"]!="empty_mask":raise ValueError("Unexpected call on empty mask")
        return
    edges,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    contoured=cv2.drawContours(rgb.copy(),edges,-1,(255,0,0),2)
    capture=capture_type()
    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=seeded(capture,173)))
    reviewer.detection_refinement(contoured,ALIASES[trace["category"]])
    body=capture.body
    content=body["messages"][0]["content"]
    key=sha(json.dumps([helper.REVISION,helper.API_SHA,helper.POLICY_SHA,body],sort_keys=True).encode())
    saved=json.loads((requests/(key+".json")).read_text())
    image=base64.b64decode(content[1]["image_url"]["url"].split(",",1)[1],validate=True)
    if (key!=trace["request_sha256"] or key!=saved["request_sha256"] or body["seed"]!=173
            or sha(image)!=trace["jpeg_sha256"] or sha(content[0]["text"].encode())!=trace["prompt_sha256"]):
        raise ValueError("Verifier request reconstruction differs")


def source_id(det):
    if not det:return None
    candidates=[q["instance"] for q in det["legal"] if q["iou"]>=.5]
    return candidates[0] if len(candidates)==1 else None


def outcome(branch, review, same_id, complete):
    det=next(iter(branch["detections"]),None)
    yes=review["status"]=="reviewed" and review["parse_ok"] and review["parsed"]=="yes"
    ident=source_id(det)
    zero=bool(det and complete and det["mask_pixels"] and det["legal"] and all(q["intersection"]==0 for q in det["legal"]))
    goals=[s["native"].get("goal") for s in det["trials"]] if det else []
    surface=ident is not None and len(goals)==3 and all(
        p and p["on_visible_depth"] and p["visible_id"]==ident for p in goals)
    return dict(achieved=int(branch["achieved"]),calls=int(review["status"]=="reviewed"),
                actions=len(branch["attempted"]),path_m=branch["path_m"],early_stop=int(branch["ordinary_stopped"]),
                accepted=int(yes),verified_legal=int(yes and ident is not None),accepted_zero=int(yes and zero),
                measured_legal_point=int(yes and surface),same_legal_point=int(yes and surface and same_id==ident),
                legal_instance=ident,source_id=same_id)


def run(a):
    import fcntl
    work=a.out
    work.mkdir(parents=True,exist_ok=True)
    lock=(work/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    commit=subprocess.check_output(["git","-C",str(a.library),"rev-parse","HEAD"],text=True).strip()
    if not commit.startswith("b93fcea"):raise ValueError("Wrong verifier")
    sys.path.insert(0,str(a.library))
    from expanded_reviews import HELPER_SHA, WIRE_SHA, NativeTransport, endpoint, load_helper
    from lockbox_top_reviews import Capture
    from view_seed_stability import SeededTransport
    for name in ("requests","masks","rows","calls"):(work/name).mkdir(exist_ok=True)
    helper=load_helper(a.helper,"near_views_native",HELPER_SHA)
    wire=load_helper(DEPLOYED/"vlm/server_wrapper.py","near_views_wire",WIRE_SHA)
    reviewer,parser=helper.native(DEPLOYED)
    reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    archive=sorted({*a.runs.glob("ch4_*/requests"),*a.cameras.parent.glob("*/requests")}-{work/"requests"})
    tx=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",work/"requests",archive,
                       a.runs/"ch4_20261211_split/offline_qwen_serial.lock",False)
    plan=json.loads((a.replay/"plan.json").read_text())
    spec=work/"protocol.json"
    design=dict(source=digest(a.cameras/"design.json"),registered=digest(a.replay/"plan.json"),seed=173,
        code=digest(Path(__file__)),verifier=commit,
        primary="Same source legal mask IoU >= .5, reached endpoint, Qwen yes, IoU >= .5 same GT id, stable all three native goals with that id and within .05 m of measured surface. Separately report any legal measured point, ambiguous or wrong acceptance, all registered denominators, costs and overlap.")
    if not spec.exists():save(spec,design)
    if json.loads(spec.read_text())!=design:raise ValueError("Changed registration")
    totals=defaultdict(Counter)
    pairs=defaultdict(Counter)
    for i,case in enumerate(plan["cases"]):
        uid=case["uid"]
        name=f"{i:03d}_{uid.replace(':','_')}.json"
        cam=a.cameras/name
        while not cam.is_file():time.sleep(4)
        row=json.loads(cam.read_text())
        used={}
        if row["selection"]=="test":
            branches=row["branches"]
            sid=source_id(branches["stay"]["detections"][0])
            for arm,b in branches.items():
                key=dict(row_sha256=row["row_sha256"],arm=arm,box_index=0,roles=["historical_near_camera"])
                path=work/"calls"/(uid.replace(":","_")+"_"+arm+".json")
                if not path.exists():
                    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(tx,173)))
                    if b["achieved"]:
                        q=endpoint(key,row,a.cameras,reviewer,tx,ALIASES[row["category"]],wire,17662,work,False)
                    else:
                        q=dict(**key,status="unreached",rgb_sha256=b["rgb_sha256"])
                    save(path,dict(q,seed=173))
                q=json.loads(path.read_text())
                if q["rgb_sha256"]!=b["rgb_sha256"] or q["seed"]!=173:raise ValueError("Camera mismatch")
                check_call(helper,Capture,SeededTransport,reviewer,q,a.cameras/uid.replace(":","_"),work/"requests")
                u=outcome(b,q,sid,row["complete_legal_map"])
                used[arm]=u
                count=totals[row["group"]+"/"+arm]
                count["sources"]+=1
                count.update({k:v for k,v in u.items() if k not in ("legal_instance","source_id")})
            for n in (2,4):
                v,w=used["retreat"+str(n)],used["ordinary"+str(n)]
                key=row["group"]+"/retreat"+str(n)
                for field in ("same_legal_point","measured_legal_point","accepted_zero"):
                    pairs[key+"/"+field][str(w[field])+"->"+str(v[field])]+=1
        dest=work/"rows"/name
        record=dict(uid=uid,t=row["source_t"],pair=row["pair"],group=row["group"],selection=row["selection"],
                    camera_sha=digest(cam),measured=used,original_success=row["original_success"])
        if dest.exists():
            if json.loads(dest.read_text())!=record:raise ValueError("Existing scores changed")
        else:save(dest,record)
    save(work/"summary.json",dict(n=len(plan["cases"]),counts=totals,pairs=pairs,spec_sha=digest(spec)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("runs","replay","cameras","library","helper","out"):p.add_argument(n,type=Path)
    run(p.parse_args())
