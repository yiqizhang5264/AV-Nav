"""Identify which originally documented source/write frames a natural paired run revisits."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from attested_history import CASES
from attested_write import contour,key


def sha_tensor(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256(str((a.dtype.str,a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def rgb_keys(rgb):
    # The sensor returns uint8 or float32 prior to provider-specific preprocessing.
    # Habitat baseline builds the batch dimension before calling HabitatMixin.act.
    return {sha_tensor(x):name for name,x in [
        ("uint8_bhwc",rgb[None]),("float32_bhwc",rgb.astype("float32")[None])]}


def sequences(root):
    wanted={f"{scene}:{idx}" for scene,idx,_ in CASES.values()}
    path=root/"diagnostics/module_events_02/timeline.jsonl.gz"
    with gzip.open(path,"rt") as f:
        result={}
        for l in f:
            a=json.loads(l);uid=a["episode_uid"]
            if uid not in wanted:
                continue
            if uid in result:
                raise ValueError("Duplicate original action sequence")
            result[uid]=[int(x["action"]) for x in a["rows"]]
    if set(result)!=wanted:
        raise ValueError("Missing selected source actions")
    return result


def trial(folder,i):
    slot=folder/"slots"/f"{i:04d}"
    rec=json.loads((slot/"completed.json").read_bytes())
    path=Path(rec["attempt"])
    return path if path.is_absolute() else slot/path


def evaluate(trace,baseline,candidate,root,history,uid,case,i,original):
    before=[json.loads(l) for l in (trace/"prefix.jsonl").read_text().splitlines()]
    assert [int(x["t"]) for x in before]==list(range(len(before)))
    native_actions=[x["action"] for x in before]
    first_diff=next((i for i,(x,y) in enumerate(zip(original,native_actions)) if x!=y),None)
    if first_diff is None and len(native_actions)!=len(original):
        first_diff=min(len(native_actions),len(original))
    evpath=trace/"ch4_attested_write.jsonl"
    ev=[json.loads(l) for l in evpath.read_text().splitlines()] if evpath.exists() else []
    cold=[dict(x) for x in ev if x["event"]=="empty_write"]
    capture={}
    for arm in ("original_review","unreviewed_write"):
        b=case["branches"][arm];t=b["t"]
        data=history/uid.replace(":","_")
        rgb=cv2.cvtColor(cv2.imread(str(data/(arm+".png"))),cv2.COLOR_BGR2RGB)
        if hashlib.sha256(rgb.tobytes()).hexdigest()!=b["rgb_sha256"]:
            raise ValueError("Supplied historic frame does not match source hash")
        with np.load(data/(arm+".npz")) as z:mask=z["predicted_mask"].astype(np.uint8)
        obj=case["category"]
        phrases={"sofa":("sofa","couch"),"tv_monitor":("tv","tv_monitor","television"),"bed":("bed",)}[obj]
        hashes={key(contour(rgb,mask),phrase) for phrase in phrases}
        keys=rgb_keys(rgb)
        anytimes=[(x["t"],keys[x["pre"]["rgb"]]) for x in before if x["pre"]["rgb"] in keys]
        events=[(x["t"],x["event"],x.get("reason",x.get("verdict"))) for x in ev
                if (x.get("reviewed_image") or x.get("image")) in hashes]
        stage=("terminal_before_historical_step" if len(before)<=t else
               "same_RGB_at_historical_step" if any(z[0]==t for z in anytimes) else
               "different_action_prefix_before_frame" if first_diff is not None and first_diff<t else
               "same_actions_before_frame_but_image_identity_unconfirmed")
        capture[arm]=dict(step=t,reproduction=stage,matching_rgb_steps=anytimes,
            matching_review_or_writes=events,historical_rgb_sha=b["rgb_sha256"])
    return dict(trial=str(trace),uid=uid,steps=len(before),historical_actions=len(original),
                first_action_difference=first_diff,anchors=capture,
                empty_writes=cold,output_native_metrics=json.loads((trace/"outcome.json").read_bytes())["metrics"])


def run(history,baseline,pair,asset,out,wait):
    out.mkdir(parents=True,exist_ok=True)
    orig=sequences(asset)
    for i,(scene,index,_) in CASES.items():
        uid=f"{scene}:{index}"
        matches=list(history.glob(f"*_{scene}_{index}.json"))
        if len(matches)!=1:raise ValueError("Expected a unique historical camera match")
        case=json.loads(matches[0].read_bytes())
        while not (pair/f"pair_{i:04d}.json").is_file():
            if not wait:return
            time.sleep(45)
        file=out/f"{i:04d}.json"
        if file.is_file():continue
        r={}
        for name,folder in (("native",baseline),("candidate",pair/"candidate")):
            r[name]=evaluate(trial(folder,i),baseline,pair,asset,history,uid,case,i,orig[uid])
        with file.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("historical_cameras","baseline","pair","asset","out"):
        p.add_argument(n,type=Path)
    p.add_argument("--wait",action="store_true");a=p.parse_args()
    run(a.historical_cameras,a.baseline,a.pair,a.asset,a.out,a.wait)
