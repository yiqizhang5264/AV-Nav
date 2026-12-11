"""Audit the natural-camera feature reconstruction against the original training camera archive."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from stop_transfer_sources import get_top,load,save,sha
from stop_transfer_evaluate import wait


def main(a):
    train=a.live/"stop_pose_calibration02"
    wait(a.live/"stop_pose_readout01/frozen.json")
    sys.path.insert(0,str(a.methods))
    from near_view_forks import common
    from score_stop_pose_calibration import public_features
    import cloud_handoff
    _,_,mapping=common(SimpleNamespace(library=a.library))
    p=train/"design.json";rows=[];n=Counter()
    for i,r in enumerate(load(p)["rows"]):
        if r["fold"]!="train":continue
        metadata=load(train/f'{i:03d}_{r["scene"]}.json')
        n[metadata["status"]]+=1
        if metadata["status"]!="bound":continue
        candidates=[(name,v) for name,v in metadata["views"].items() if v["achieved"] and v["top"] is not None]
        chosen=sorted(candidates,key=lambda pair:sha((metadata["uid"]+"/"+pair[0]).encode()))[:2]
        folder=train/(metadata["scene"]+"_"+str(metadata["row_index"]))
        for name,v in chosen:
            top=v["top"]
            with np.load(folder/(name+".npz")) as z:mask=np.ascontiguousarray(z["predicted_mask"],dtype=np.uint8);depth=z["depth"]
            if sha(mask.tobytes())!=top["mask_sha"] or sha(depth.tobytes())!=v["depth_sha"]:raise ValueError("Training image archive not bound")
            x=get_top(top,mask,depth,metadata["category"],True,mapping,cloud_handoff,public_features,False)
            original=public_features(top)
            diff={key:abs(float(x[key])-float(original[key])) for key in original}
            rows.append(dict(uid=metadata["uid"],name=name,max_abs=max(diff.values()),differences=diff))
    out=a.out;out.mkdir(exist_ok=False,parents=True)
    save(out/"rows.json",rows)
    save(out/"summary.json",dict(rows=len(rows),n_scenes=len({r["uid"] for r in rows}),statuses=n,
          tolerance=1e-5,all_passed=all(r["max_abs"]<=1e-5 for r in rows),
          max_error={k:max(r["differences"][k] for r in rows) for k in rows[0]["differences"]} if rows else {}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("live","methods","library","out"):p.add_argument(n,type=Path)
    main(p.parse_args())
