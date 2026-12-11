"""Fit the input-only primitive budget and emit immutable prospective action requests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from ray_relay import fit_price,ray_scores,select
from voxel_context_source import digest,put

FIT_PROTOCOL="cf9aa2dabe6213330bc35c7faac02d62cf1ccdc889d304fc349a76e92f552dd1"
DEV_MANIFEST="55e20ae585ded3d9c4c85245c252f801f42f21b1d14ebe8345944ad537091d37"


def summarize(rows,price):
    groups=Counter(r["status"] for r in rows)
    weak=[r for r in rows if r["status"]=="weak"]
    decisions={}
    for model in ("censored","point"):
        names=[select(r["model"],price,model) for r in weak]
        amount=sum(len(r["model"]["plans"][k]) for r,k in zip(weak,names))
        decisions[model]=dict(arms=Counter(names),actions=amount,moved=sum(bool(r["model"]["plans"][k]) for r,k in zip(weak,names)))
    decisions["different_commands"]=sum(r["model"]["plans"][select(r["model"],price,"censored")]!=r["model"]["plans"][select(r["model"],price,"point")] for r in weak)
    return dict(n=len(rows),status=groups,decisions=decisions)


def fit(a):
    src=a.root
    assert digest((src/"protocol.json").read_bytes())==FIT_PROTOCOL
    proto=json.loads((src/"protocol.json").read_text());rows=[]
    for ep in proto["samples"]:
        x={k:ep[k] for k in ("row_sha256","scene","row_index","category")}
        p=src/(ep["scene"]+"_"+str(ep["row_index"]))
        if not (p/"before_branches.json").is_file():
            x["status"]="no_source_cue"
        else:
            log=json.loads((p/"before_branches.json").read_text())
            score=log["prefix"][-1]["target_boxes"][0]["confidence"]
            x.update(status="weak" if score<.8 else "strong",confidence=score)
            if score<.8:
                z=np.load(p/"stay.npz")
                assert digest(z["predicted_mask"].tobytes())==log["source_mask_sha256"]
                depth_norm=(np.clip(z["depth"],.5,5)-.5)/4.5
                x["model"]=ray_scores(depth_norm,z["predicted_mask"])
        rows.append(x)
    assert len(rows)==len({r["row_sha256"] for r in rows})==288
    price,curve=fit_price([r["model"] for r in rows if r["status"]=="weak"])
    a.out.mkdir(parents=True,exist_ok=False)
    put(a.out/"fit_geometry.json",rows)
    put(a.out/"seal.json",dict(price=price,curve=curve,summary=summarize(rows,price),
        fit_sha=FIT_PROTOCOL,prospective_manifest_sha=DEV_MANIFEST,fit_geometry_sha=digest((a.out/"fit_geometry.json").read_bytes()),
        method_source=digest(Path(__file__).with_name("ray_relay.py").read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    fit(p.parse_args())
