"""Apply registered geometric and action models to moved training-scene cameras, with scene-held-out diagnostics."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def load(path,name):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def process(a):
    model=read(a.model); geom=load(a.geometry_code,"frozen_geometry"); paired=load(a.value_code,"paired_value")
    if sha(a.geometry_code)!=model["geometry_implementation"] or sha(a.value_code)!=model["code_sha"]:
        raise ValueError("Changed frozen implementations")
    if sha(a.model)!="96b4ef812b2599a93097a90e8e6bb38c74f0392a44fa67e7077a5e98c938b8ed":
        raise ValueError("Changed model")
    proto=read(a.run/"protocol.json")
    rows=[json.loads(line) for line in (a.run/"outcomes.jsonl").read_text().splitlines()]
    if len(rows)!=read(a.run/"complete.json")["n"] or len(rows)!=len(proto["attempts"]):
        raise ValueError("Incomplete natural attempts")
    source=read(a.manifest)
    registered={r["row_sha256"]:r for r in source["pilot"] if r["fold"]=="fit"}
    if proto["manifest_sha256"]!=sha(a.manifest):raise ValueError("Unmatched source registration")
    forecasts=[]
    for r,attempt in zip(rows,proto["attempts"]):
        if r["row_sha256"] not in registered or r["row_sha256"]!=read(Path(attempt)/"record.json")["row_sha256"]:
            raise ValueError("Uid mismatch")
        if not r["acquired"]:
            forecasts.append(dict(uid=r["row_sha256"],acquired=False));continue
        directory=a.run/(r["scene"]+"_"+str(r["row_index"]))
        binding=read(directory/"binding.json")
        if not all(all(entry["match"].values()) for entry in binding["hash_rows"][:r["policy_step"]+1]):
            raise ValueError("Unbound physical trajectory")
        with np.load(directory/"stay.npz",allow_pickle=False) as z:
            depth,mask=z["depth"],z["predicted_mask"].astype(bool)
        g=geom.score(depth,mask,True)
        if g["commands"]!={b:z["commands"] for b,z in r["branches"].items()}:
            raise ValueError("Frozen camera choices mismatch")
        raw_model=paired.predictors(model["fit_scenes"],model["table"])
        # The registered fit model's table stores separate per-scene contributions.
        # Exclude the entire physical scene from all bootstrap vectors; no recalibration.
        remaining=[s for s in model["fit_scenes"] if s!=r["scene"]]
        no_scene=paired.predictors(remaining,model["table"])
        out=dict(uid=r["row_sha256"],scene=r["scene"],row=r["row_index"],source_t=r["policy_step"],acquired=True,models={})
        source_gt=r["branches"]["stay"]["detections"][0]["gt"]
        for name,tab in [("locked_model_in_sample",raw_model),("omit_whole_source_scene",no_scene)]:
            base,selected,scores=paired.choose(r["prefix"],r["frozen_ranks"]["scores"],g,tab)
            out["models"][name]=dict(reference=base,selected=selected,scores=scores,
                selected_label=paired.outcome(source_gt,r["branches"][selected]),action_count=len(g["commands"][selected]))
        choices={"ordinary":r["branches"][r["ordinary_next"]],"direct_toward_mask":r["controls"]["direct_aim"],"stationary":r["branches"]["stay"]}
        out["controls"]={s:dict(commands=v["commands"],label=paired.outcome(source_gt,v)) for s,v in choices.items()}
        out["geometry_choices"]=g["choices"]
        forecasts.append(out)
    with a.out.open("x") as f:json.dump(dict(model_sha=sha(a.model),fit_registration=sha(a.manifest),nature="Moved real navigation camera. The raw frozen model has physical-scene overlap; leave-one-scene-out is an additional diagnostic. Neither is an independent navigation efficacy test.",outcomes_sha=sha(a.run/"outcomes.jsonl"),rows=forecasts),f,indent=2,allow_nan=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("run","manifest","geometry_code","value_code","model","out"):p.add_argument(x,type=Path)
    process(p.parse_args())
