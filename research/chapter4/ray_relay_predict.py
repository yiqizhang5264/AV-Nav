"""Produce the pre-registered 180-row action request from source-only public records."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import time
import os
import numpy as np
from ray_relay import ray_scores,select
from ray_relay_calibrate import DEV_MANIFEST
from voxel_context_source import digest,put


def execute(a):
    if a.out.exists():raise FileExistsError(a.out)
    reg=json.loads(a.manifest.read_text())
    assert digest(a.manifest.read_bytes())==DEV_MANIFEST
    seal=json.loads(a.fit.read_text())
    if seal["method_source"]!=digest(Path(__file__).with_name("ray_relay.py").read_bytes()):
        raise ValueError("Frozen input-only action policy changed")
    price=seal["price"];assert price==0. and seal["prospective_manifest_sha"]==DEV_MANIFEST
    ready=a.source/"ready.json"
    while not ready.is_file():
        if not a.wait:raise ValueError("Prospective source has not been sealed")
        time.sleep(20)
    marker=json.loads(ready.read_text())
    index=a.source/"sources.jsonl"
    assert marker["manifest_sha256"]==DEV_MANIFEST and marker["sources_sha256"]==digest(index.read_bytes())
    registered={r["row_sha256"]:r for r in reg["rows"]}
    public=[json.loads(s) for s in index.read_text().splitlines()]
    assert len(registered)==len(public)==marker["n"]==180 and {r["row_sha256"] for r in public}==set(registered)
    details=[];requested=[];stats=Counter()
    for r in public:
        uid=r["row_sha256"];folder=a.source/uid
        assert r["category"]==registered[uid]["category"] and json.loads((folder/"result.json").read_text())==r
        controls={};detail={"row_sha256":uid}
        if not r["acquired"]:
            status="no_source_cue"
            assert not r["target_boxes"]
        elif r["target_boxes"][0]["confidence"]>=.8:status="strong"
        else:
            status="weak"
            p=folder/r["source_arrays"]
            if digest(p.read_bytes())!=r["npz_sha256"]:raise ValueError("Source RGBD packet changed")
            with np.load(p) as z:
                d=z["depth_norm"];m=z["predicted_mask"]
                assert digest(d.tobytes())==r["depth_norm_sha256"] and digest(m.tobytes())==r["mask_sha256"]
                v=ray_scores(d,m)
            controls.update(relay_stay=[],relay_forward=[1],relay_straight4=[1,1,1,1])
            detail["geometry"]=v
            for mode in ("censored","point"):
                name=select(v,price,mode)
                controls["relay_"+mode]=v["plans"][name]
                stats[mode+"_actions"]+=len(v["plans"][name])
                stats[mode+"_moved"]+=bool(v["plans"][name])
            stats["different_commands"]+=controls["relay_censored"]!=controls["relay_point"]
        stats[status]+=1;detail["status"]=status
        details.append(detail);requested.append(dict(row_sha256=uid,controls=controls))
    with tempfile.TemporaryDirectory(dir=a.out.parent,prefix=".rayrelay-") as tmp:
        stage=Path(tmp)/"sealed";stage.mkdir()
        put(stage/"source_geometry.json",details)
        action=stage/"actions.jsonl"
        action.write_text("".join(json.dumps(q,sort_keys=True)+"\n" for q in requested))
        put(stage/"seal.json",dict(n=len(requested),stats=stats,price=price,manifest_sha=DEV_MANIFEST,
            fit_seal_sha=digest(a.fit.read_bytes()),source_index_sha=marker["sources_sha256"],
            action_sha=digest(action.read_bytes()),method_sha=seal["method_source"]))
        os.rename(stage,a.out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("manifest","source","fit","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--wait",action="store_true")
    execute(p.parse_args())
