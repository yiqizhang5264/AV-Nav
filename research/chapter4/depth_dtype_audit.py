"""Source-only census of metric depths lost to the deployed int32 cast."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from voxel_context_source import HISTORICAL, POLICY, digest, put

MANIFESTS={"fit":"ce5a21b2137dc08caf9f9a60e2c3c8de0bbd7a33ea0fbf5bf322bcbe22723b6d",
           "development":"5b80ae5222a08f1a235711603e703da101f3308e4c23433416b2e8f7af99e413"}


def main(a):
    os.chdir(POLICY);sys.path[:]=[str(POLICY),*filter(None,json.loads(HISTORICAL.read_text())["paths"])]
    import numpy as np
    import cv2
    from depth_camera_filtering import filter_depth
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    selected, summary={},{}
    for fold,root in (("fit",a.fit),("development",a.development)):
        proto=json.loads((root/"protocol.json").read_text())
        if proto["manifest_sha256"]!=MANIFESTS[fold] or proto["folds"]!=[fold]:raise ValueError("Panel identity differs")
        rows=[]
        for r in proto["samples"]:
            folder=root/(r["scene"]+"_"+str(r["row_index"]))
            x={k:r[k] for k in ["row_sha256","scene","row_index","category","fold"]}
            if (folder/"before_branches.json").is_file():
                c=json.loads((folder/"before_branches.json").read_text())
                z=np.load(folder/"stay.npz")
                mask,d=z["predicted_mask"],z["depth"]
                assert c["uid"]==x["row_sha256"] and digest(mask.tobytes())==c["source_mask_sha256"]
                met=filter_depth((np.clip(d,.5,5)-.5)/4.5,blur_type=None)*4.5+.5
                quant=(met>0)&(met<1)
                x.update(status="usable" if mask.any() else "empty_mask",source_dir=str(folder),
                         right_turns=c["prefix"][-1]["right_turns"],source_rgb=c["source_rgb_sha256"],
                         mask_pixels=int(mask.sum()),camera_pixels=int(d.size),camera_cast_zero=int(quant.sum()),
                         mask_cast_zero=int(quant[mask].sum()),mask_raw_half_to_one=int(((d[mask]>=.5)&(d[mask]<1)).sum()),
                         mask_raw_below_half=int((d[mask]<.5).sum()))
            else:x["status"]="no_saved_cue"
            rows.append(x)
        elig=[r for r in rows if r["status"]=="usable"]
        selected[fold]=[min((r for r in elig if r["category"]==c),key=lambda r:r["row_sha256"])
                        for c in sorted({r["category"] for r in elig})]
        def summary_rows(items):
            vals=np.array([r["mask_cast_zero"]/r["mask_pixels"] for r in items])
            return dict(n=len(items),any=int((vals>0).sum()),majority=int((vals>=.5).sum()),
                complete=int((vals==1).sum()),mean_mask_fraction=float(vals.mean()),median_mask_fraction=float(np.median(vals)),
                total_mask_pixels=sum(r["mask_pixels"] for r in items),total_cast_zero=sum(r["mask_cast_zero"] for r in items),
                camera_fraction=sum(r["camera_cast_zero"] for r in items)/sum(r["camera_pixels"] for r in items))
        summary[fold]=dict(status=Counter(r["status"] for r in rows),population=len(rows),eligible=summary_rows(elig),
                           by_class={c:summary_rows([r for r in elig if r["category"]==c]) for c in sorted({r["category"] for r in elig})})
        put(a.out/(fold+".json"),rows)
    assert not ({r["scene"] for r in selected["fit"]}&{r["scene"] for r in selected["development"]})
    put(a.out/"cases.json",selected);put(a.out/"summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("fit","development","out"):p.add_argument("--"+n,type=Path,required=True)
    main(p.parse_args())
