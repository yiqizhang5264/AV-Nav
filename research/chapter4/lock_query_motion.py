"""Make a new-start prediction from the sealed public camera release; never open endpoint observations."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
from query_motion_policy import choose, features
from source_pair import digest,save


MODEL="3ceb2a9d30587d358f2181032d6b90f1a36a20539879856dd91978057a7a2388"
COHORT="55e20ae585ded3d9c4c85245c252f801f42f21b1d14ebe8345944ad537091d37"


def actions(method,score):
    if method in ("native_stay","review_stay"):
        return dict(always=[])
    if method=="native_stay_or_forward":
        return dict(always=[] if score>=.8 else [1])
    if method=="move_and_review":
        return dict(always=[1])
    if method=="review_first_then_native_forward":
        return dict(if_source_yes=[],otherwise=[1])
    raise ValueError(method)


def predict(public,row,models):
    uid=row["row_sha256"]
    if not re.fullmatch("[0-9a-f]{64}",uid):raise ValueError("Invalid public row identity")
    if row["source_arrays"]!="source.npz" or row["source_image"]!="source.png":
        raise ValueError("Unexpected archive path")
    folder=public/uid
    if digest(folder/"source.npz")!=row["npz_sha256"] or digest(folder/"source.png")!=row["png_sha256"]:
        raise ValueError("Unbound source files")
    rgb=cv2.cvtColor(cv2.imread(str(folder/"source.png")),cv2.COLOR_BGR2RGB)
    with np.load(folder/"source.npz",allow_pickle=False) as z:
        depth=z["depth_norm"]
        mask=z["predicted_mask"]
        typed=((rgb,"rgb_sha256"),(depth,"depth_norm_sha256"),(mask,"mask_sha256"))
        if any(hashlib.sha256(a.tobytes()).hexdigest()!=row[k] for a,k in typed):raise ValueError("Unbound source features")
        if rgb.dtype!=np.uint8 or mask.dtype!=bool or depth.dtype!=np.float32:
            raise ValueError("Unexpected deployed source type")
        if not row["acquired"]:
            if row["target_boxes"]:raise ValueError("Non-acquisition has a target proposal")
            return dict(row_sha256=uid,controls={},choices={},features=None)
        score=row["target_boxes"][0]["confidence"]
        feat=features(score,mask,depth)
    controls={"query_source_stay":[],"query_one_forward":[1]}
    choices={}
    for mode,coefs in models.items():
        method=choose(coefs,mode,feat)
        rules=actions(method,score)
        for condition,seq in rules.items():
            controls["query_"+mode+"_"+condition]=seq
        choices[mode]=dict(method=method,commands=rules)
    return dict(row_sha256=uid,controls=controls,choices=choices,features=feat)


def run(public,model,out):
    if digest(model)!=MODEL:raise ValueError("Model changed before release")
    m=json.loads(model.read_text())
    out.mkdir(parents=True,exist_ok=True)
    contract=out/"preregister.json"
    design=dict(model_sha=MODEL,queue_sha=COHORT,code_sha=digest(Path(__file__)),models=list(m["models"]),
                enrollment=180,decision="Either issue the frozen current-view query, move forward then query, or let native continue. Requests conditional on observed prior review are specified before follow-up observations.")
    if not contract.exists():save(contract,design)
    if json.loads(contract.read_text())!=design:raise ValueError("Prediction registration differs")
    while not (public/"ready.json").is_file():time.sleep(10)
    src=public/"sources.jsonl"
    ready=json.loads((public/"ready.json").read_text())
    source_sha=digest(src)
    if source_sha not in json.dumps(ready):raise ValueError("Source readiness document does not bind table")
    rows=list(map(json.loads,src.open()))
    if len(rows)!=180 or len({q["row_sha256"] for q in rows})!=180:raise ValueError("Wrong number of new starts")
    decisions=[predict(public,q,m["models"]) for q in rows]
    with (out/"commands.jsonl").open("x") as f:
        for r in decisions:f.write(json.dumps(r,allow_nan=False)+"\n")
    save(out/"locked.json",dict(src_sha=source_sha,ready_sha=digest(public/"ready.json"),
         model_sha=MODEL,choices_sha=digest(out/"commands.jsonl"),registered=len(rows),issued_ns=time.time_ns()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("public","model","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.public,a.model,a.out)
