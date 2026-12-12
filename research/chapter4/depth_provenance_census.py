"""Test whether hole filling or camera height changes the measured-surface review decision."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from cloud_handoff import native_methods
from review_reuse_cameras import rotation
from source_pair import digest, save
from summarize_review_transfer import GROUPS


def read(path):
    return json.loads(path.read_text())


def run(base, module, out):
    source = base / "review_transfer_census01"
    out.mkdir(parents=True, exist_ok=False)
    reference = read(base / "reuse_surface_comparison01/design.json")["live_code"]
    if digest(module) != reference:
        raise ValueError("Association implementation changed")
    save(out/"design.json", dict(reference=digest(source/"rows.json"),module=reference,code=digest(Path(__file__)),
         factors="For every bound pair in the unchanged 344-body census, cross raw observed normalized depth vs deployed hole-filled normalized depth with flat vs actual relative camera height. Keep original contour, fixed 2048-pixel deterministic sampler, 10-cm bidirectional neighborhoods and native 10/30% rule unchanged. Match original native-flat association row-by-row before publication. Evaluate accepted matched/zero/unknown writes using the same bound review at each endpoint. This is a depth-provenance diagnostic; no trajectory suffix or online GPS-floor check is imputed."))
    spec=importlib.util.spec_from_file_location("attested_frozen_depth_check",module)
    live=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=live
    spec.loader.exec_module(live)
    filt=native_methods()[-1]
    rows={q["uid"]:q for q in read(source/"rows.json")}
    axes=np.array([[0,-1,0],[0,0,1],[-1,0,0]])
    f=320/np.tan(np.deg2rad(79/2))
    totals=defaultdict(Counter)
    output=[]
    for cohort,(reg,cam,review,surface) in GROUPS.items():
        cases=read(base/reg/"physical_registration.json")["rows"]
        for i,c in enumerate(cases):
            uid=c["uid"]
            row=rows[uid]
            if row["status"]!="bound_pair":
                output.append(dict(uid=uid,cohort=cohort,status=row["status"]))
                continue
            name=f"{i:03d}_{uid.replace(':','_')}.json"
            cp=base/cam/name
            rp=base/review/"reviews"/name
            a,b=read(cp),read(base/surface/name)
            if digest(rp)!=b["review_sha"] or digest(cp)!=read(rp)["source_sha"]:
                raise ValueError("Physical registration changed")
            sample=defaultdict(list)
            frame_counts=[]
            for k in ("original_review","unreviewed_write"):
                obs=a["branches"][k]
                with np.load(base/cam/uid.replace(":","_")/(k+".npz"),allow_pickle=False) as z:
                    raw=(z["depth"].clip(.5,5.)-.5)/4.5
                    mask=z["predicted_mask"].astype(bool)
                filtered=filt(raw.copy(),blur_type=None)
                ok=lambda depth: mask & np.isfinite(depth) & (depth>0) & (depth<1)
                ro,fo=ok(raw),ok(filtered)
                frame_counts.append(dict(pixels=int(mask.sum()),raw=int(ro.sum()),filtered=int(fo.sum()),
                    added=int(np.sum(fo&~ro)),removed=int(np.sum(ro&~fo)),
                    changed_common=int(np.count_nonzero((ro&fo)&(abs(raw-filtered)>1e-6)))))
                for height in ("flat","physical"):
                    tf=np.eye(4)
                    tf[:3,:3]=rotation(obs["rotation"])@axes
                    tf[:3,3]=obs["position"]
                    if height=="flat":tf[1,3]=0.
                    for ver,data in (("raw",raw),("filled",filtered)):
                        sample[ver+"/"+height].append(live.project(data,mask,tf,.5,5.,f,f))
            arms={}
            for k,points in sample.items():
                same,ab,ba=live.association(*points)
                query=not same and not b["exact_request"]
                accept=not query or b["endpoint_review"]=="yes"
                arms[k]=dict(same=same,ab=ab,ba=ba,query=query,accept=accept)
                for group in (cohort,"all"):
                    total=totals[group+"/"+k]
                    total["query"]+=int(query)
                    total["accepted/"+b["endpoint_mask"]]+=int(accept)
                    total["associated"]+=int(same)
            for height in ("flat","physical"):
                z=arms["filled/"+height]
                if z["same"]!=b[height]["same"] or max(abs(z["ab"]-b[height]["forward"]),abs(z["ba"]-b[height]["reverse"]))>1e-8:
                    raise ValueError("Unable to reproduce measured association for "+uid)
            output.append(dict(uid=uid,cohort=cohort,status="bound",role=b["endpoint_mask"],frames=frame_counts,arms=arms))
    bound=[v for v in output if "arms" in v]
    if len(bound)!=342 or len(output)!=344:
        raise ValueError("Incorrect paired denominators")
    switches={}
    for k in ("raw/flat","filled/physical","raw/physical"):
        switches[k]=[q["uid"] for q in bound if q["arms"][k]["same"]!=q["arms"]["filled/flat"]["same"]]
    frames=[f for q in bound for f in q["frames"]]
    save(out/"rows.json",output)
    save(out/"summary.json",dict(registered=len(output),bound=len(bound),counts=totals,spatial_switches=switches,
        frame_counts={k:sum(f[k] for f in frames) for k in frames[0]},frames_with_added=sum(q["added"]>0 for q in frames),
        frames_with_removed=sum(q["removed"]>0 for q in frames),frames_with_changed_common=sum(q["changed_common"]>0 for q in frames)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("base","module","out"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    run(a.base,a.module,a.out)
