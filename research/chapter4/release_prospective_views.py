"""Seal a source-only camera deck for prospective selection without loading outcome tables."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def publish(a):
    protocol=read(a.run/"protocol.json")
    if sha(a.manifest)!=protocol["manifest_sha256"] or read(a.manifest)["pilot"]!=protocol["samples"]:
        raise ValueError("Incorrect sealed sample")
    code=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip()
    lockdoc=dict(source_manifest_sha=sha(a.manifest),source_forecaster_sha=sha(a.forecaster),
                 paths=[str(a.manifest),str(a.forecaster)],protocol_sha=sha(a.run/"protocol.json"),deck_code=code,
                 selection="Only sourced first-cue RGB, metric depth and SAM mask; no scene labels, instance IDs, branch outputs, legal visibility, Qwen calls, success or outcomes loaded. Raw source identity retained for pairing.")
    reg=a.run/"source_release_registration.json"
    with reg.open("x") as f:json.dump(lockdoc,f,indent=2)
    deadline=time.monotonic()+a.wait_hours*3600
    while not (a.run/"metrics_complete.json").is_file():
        if time.monotonic()>deadline:raise TimeoutError("Source-camera forecast release timeout")
        time.sleep(5)
    forecast=a.run/"surface_predictions_ad5379c.json";pred=read(forecast)
    if pred["implementation"]!=lockdoc["source_forecaster_sha"] or pred["manifest_sha256"]!=lockdoc["source_manifest_sha"]:
        raise ValueError("Unmatched geometry forecast release")
    geoms={q["uid"]:q for q in pred["rows"]}
    if set(geoms)!={r["row_sha256"] for r in protocol["samples"]}:raise ValueError("Incomplete or extra source rows")
    deck=a.run/"source_only_views.jsonl"
    with deck.open("x") as stream:
        for row in protocol["samples"]:
            folder=a.run/(row["scene"]+"_"+str(row["row_index"]));g=geoms[row["row_sha256"]]
            sample={k:row[k] for k in ("row_sha256","scene","row_index","category")}
            prefile=folder/"before_branches.json"
            if g["triggered"]!=prefile.is_file():raise ValueError("Incomplete camera source")
            sample["acquired"]=g["triggered"]
            if prefile.is_file():
                pre=read(prefile)
                with np.load(folder/"stay.npz",allow_pickle=False) as inp:
                    z,m=inp["depth"],inp["predicted_mask"].astype(bool)
                if (hashlib.sha256(z.tobytes()).hexdigest()!=g["source_depth_sha256"]
                        or hashlib.sha256(m.tobytes()).hexdigest()!=pre["source_mask_sha256"]
                        or pre["source_rgb_sha256"]!=g["source_rgb"] or pre["uid"]!=row["row_sha256"]
                        or pre["prefix"][-1]["rgb_sha256"]!=pre["source_rgb_sha256"]):
                    raise ValueError("Source state is inconsistent")
                valid=z[m&np.isfinite(z)&(z>=.5)&(z<=5)]
                sample.update(prefix=pre["prefix"],frozen_ranks=pre["frozen_ranks"],geometry=g,
                    source_frame=str(folder/"stay.png"),source_depth_mask=str(folder/"stay.npz"),
                    source_mask_sha=pre["source_mask_sha256"],mask_pixels=int(m.sum()),valid_mask_depth_count=len(valid),
                    mask_depth_q10_q50_q90=np.quantile(valid,[.1,.5,.9]).tolist() if len(valid) else None)
            stream.write(json.dumps(sample,allow_nan=False)+"\n")
    meta=dict(registration_sha256=sha(reg),manifest_sha256=lockdoc["source_manifest_sha"],forecasts_sha256=sha(forecast),blind_source_sha256=sha(deck),
              source_only_file=str(deck),rows=len(protocol["samples"]))
    with (a.run/"frozen_predictions_ready.json").open("x") as f:json.dump(meta,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","manifest","forecaster"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--wait-hours",type=float,default=12);publish(p.parse_args())
