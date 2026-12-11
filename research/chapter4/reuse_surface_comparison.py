"""Compare the live measured-surface association rule with the prespecified two-image overlap check."""
import argparse
from collections import Counter,defaultdict
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from cloud_handoff import native_methods
from review_reuse_cameras import rotation
from source_pair import digest,save


def run(a):
    if not subprocess.check_output(["git","-C",str(a.module.parent),"rev-parse","HEAD"],text=True).startswith("2e3a2ae"):
        raise ValueError("Unexpected frozen live rule")
    spec=importlib.util.spec_from_file_location("frozen_native_review_association",a.module)
    live=importlib.util.module_from_spec(spec);sys.modules[spec.name]=live;spec.loader.exec_module(live)
    filt=native_methods()[-1]
    plan=json.loads(a.registration.read_text())
    a.out.mkdir(exist_ok=False,parents=True)
    save(a.out/"design.json",dict(source=digest(a.registration),live_code=digest(a.module),analysis=digest(Path(__file__)),
        method="Run exact frozen 2048-point online projector and 10/30% bidirectional kNN, once with flat camera-height translation used by native object mapping and once with observed physical height. Compare against frozen 1024-ray 10/10% mask+depth reprojection. Online module also requires same internal floor. Historical paired floor variable is not logged: report conditional spatial criterion and elevation difference; do not claim exact deployed action for uninstrumented floors. Identical image/contour request may be reused without a new call."))
    counts=defaultdict(Counter);rows=[]
    fx=320/np.tan(np.deg2rad(79/2))
    # Convert local forward/left/up axes into the Habitat optical frame (+X,-Y,-Z in image right/down/forward).
    axes=np.array([[0,-1,0],[0,0,1],[-1,0,0]])
    for i,c in enumerate(plan["rows"]):
        name=f"{i:03d}_{c['uid'].replace(':','_')}.json"
        p=a.verification/"reviews"/name
        while not p.exists():time.sleep(4)
        obs=json.loads(p.read_text());record=a.cameras/name;v=json.loads(record.read_text())
        if digest(record)!=obs["source_sha"]:raise ValueError("Camera mismatch")
        q=dict(uid=c["uid"],status=obs["status"],review_sha=digest(p))
        if obs["status"]=="bound_pair":
            folder=a.cameras/c["uid"].replace(":","_")
            sets={k:[] for k in ("flat","physical")}
            for arm in ("original_review","unreviewed_write"):
                f=v["branches"][arm]
                with np.load(folder/(arm+".npz"),allow_pickle=False) as z:
                    dep=filt((z["depth"].clip(.5,5.)-.5)/4.5,blur_type=None)
                    mask=z["predicted_mask"]
                    for k,storage in sets.items():
                        tf=np.eye(4);tf[:3,:3]=rotation(f["rotation"])@axes
                        tf[:3,3]=f["position"]
                        if k=="flat":tf[1,3]=0.
                        storage.append(live.project(dep,mask,tf,.5,5.,fx,fx))
            projection=obs["surface_supported"]
            q.update(study10=projection,dominant=obs["dominant_relation"],
                     height_difference=float(v["branches"]["unreviewed_write"]["position"][1]-v["branches"]["original_review"]["position"][1]))
            for k,points in sets.items():
                same,ab,ba=live.association(*points)
                q[k]=dict(same=same,forward=ab,reverse=ba,sizes=[len(x) if x is not None else 0 for x in points])
            a1,b1=obs["labels"]["original_review"],obs["labels"]["unreviewed_write"]
            exact=a1["request"] is not None and a1["request"]==b1["request"]
            q.update(exact_request=exact,endpoint_mask=b1["role"],endpoint_review=b1["answer"])
            for key,accept_spatial in [("reprojection10",projection),("native_flat",q["flat"]["same"]),("native_physical",q["physical"]["same"])]:
                needs=not accept_spatial and not exact
                accept=not needs or b1["answer"]=="yes"
                counts[key].update(dict(additional_calls=int(needs),accepted=int(accept),matched=int(accept and b1["role"]=="matched"),
                    zero=int(accept and b1["role"]=="zero"),unresolved=int(accept and b1["role"]=="partial_or_unknown")))
            counts["agreement"][f'{projection}/{q["flat"]["same"]}']+=1
            counts["dominant_relation_with_native_flat"][f'{q["dominant"]}/{q["flat"]["same"]}']+=1
        rows.append(q)
        save(a.out/name,q)
    save(a.out/"summary.json",dict(registered=len(rows),counts=counts,status=Counter(q["status"] for q in rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("registration","cameras","verification","module","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
