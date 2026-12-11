"""Apply the existing native cold-map replay and pre-frozen surface rule to the 180-start panel."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from attested_pair_endpoints import analyze


def check(path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("A sealed source changed: "+str(path))


def run(base,helper,out,wait):
    complete=base/"confirmations/complete.json"
    while not complete.is_file():
        if not wait:return
        time.sleep(20)
    if hashlib.sha256((helper/"cloud_handoff.py").read_bytes()).hexdigest()!="b3bcd4e8c6db39c6ef6c4bb5883c75a8ca0038c740b9384b091a996a0f645727":
        raise ValueError("Native admission replay changed")
    sys.path.insert(0,str(helper))
    from cloud_handoff import native_methods, replay, ALIASES
    source=base/"endpoints"
    srcfile=source/"outcomes.jsonl"
    check(srcfile,json.loads((source/"complete.json").read_bytes())["sha"])
    qfile=base/"confirmations/decisions.jsonl"
    check(qfile,json.loads(complete.read_bytes())["sha256"])
    q={(v["row_sha256"],v["arm"]):v for v in map(json.loads,qfile.read_text().splitlines())}
    m,native,_,offset,get_fov,filter_depth=native_methods()
    focal=320/np.tan(np.deg2rad(79/2))
    out.mkdir(parents=True,exist_ok=False)
    cloud=out/"cloud";cloud.mkdir()
    with (cloud/"endpoints.jsonl").open("x") as stream:
        for c in map(json.loads,srcfile.read_text().splitlines()):
            uid=c["row_sha256"]
            for arm,b in c["branches"].items():
                v=q[(uid,arm)]
                if not b["achieved"] or v["status"]!="reviewed" or v["score"]<.80:
                    continue
                if v["rgb_sha256"]!=b["rgb_sha256"]:
                    raise ValueError("Camera review did not match")
                with np.load(source/(c["scene"]+"_"+str(c["row_index"]))/(arm+".npz")) as z:
                    raw=z["depth"]
                    mask=z["predicted_mask"].astype(np.uint8)
                if hashlib.sha256(raw.tobytes()).hexdigest()!=b["depth_sha256"]:
                    raise ValueError("Camera depth did not match")
                processed=filter_depth((raw.clip(.5,5)-.5)/4.5,blur_type=None)
                outer=bool(offset(None,mask))
                trials=[]
                if not np.array_equal(processed,np.ones_like(processed)):
                    for seed in (0,1,2):
                        admission=replay(m,native,ALIASES[c["category"]],processed,mask,raw,
                                         focal,get_fov(focal,640),seed,outer)
                        trials.append(dict(seed=seed,native=admission))
                record=dict(row_sha256=uid,row_index=c["row_index"],scene=c["scene"],category=c["category"],
                            arm=arm,review=v["parsed"],top_gt=b["detections"][0]["gt"],score=v["score"],
                            mask_sha=hashlib.sha256(mask.astype(bool).tobytes()).hexdigest(),trials=trials,
                            outer_offset=outer)
                stream.write(json.dumps(record,allow_nan=False)+"\n")
    analyze(source,cloud,out/"effects",base/"registration/manifest.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","helper","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--wait",action="store_true");a=p.parse_args();run(a.base,a.helper,a.out,a.wait)
