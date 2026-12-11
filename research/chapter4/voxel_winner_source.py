"""Compute native single-frame winner fields on six sealed fit source views on CPU."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from voxel_context_source import HISTORICAL, POLICY, PROTOCOL_HASH, digest, put


def run(a):
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1")
    os.chdir(POLICY)
    sys.path[:]=[str(POLICY),*filter(None,json.loads(HISTORICAL.read_text())["paths"])]
    import numpy as np
    import torch
    from scipy.spatial import ConvexHull, QhullError
    from PIL import Image
    from ultralytics import SAM
    from depth_camera_filtering import filter_depth
    from vlfm.mapping.openfusion.state import CFState
    torch.set_num_threads(2)
    if digest((a.data/"protocol.json").read_bytes())!=PROTOCOL_HASH:raise ValueError("Unexpected source panel")
    seal=json.loads((a.features/"seal.json").read_text())
    if digest((a.features/"features.jsonl").read_bytes())!=seal["feature_sha256"]:raise ValueError("Feature seal differs")
    rows=[json.loads(s) for s in (a.features/"features.jsonl").read_text().splitlines()]
    cases=[min((r for r in rows if r["status"]=="usable" and r["category"]==c),
               key=lambda r:r["row_sha256"]) for c in sorted({r["category"] for r in rows})]
    assert len(cases)==6
    a.out.mkdir(exist_ok=False,parents=True)
    weights=POLICY/"data/sam2.1_b.pt"
    put(a.out/"registration.json",dict(cases=cases,weights_sha256=digest(weights.read_bytes()),
        state_file_sha256=digest((POLICY/"vlfm/mapping/openfusion/state.py").read_bytes()),device="cpu"))
    sam=SAM(str(weights))
    # Native methods below consume arrays and camera intrinsics, never online world state.
    st=object.__new__(CFState)
    st.depth_scale=1.
    start=time.monotonic()
    for r in cases:
        case_start=time.monotonic()
        folder=a.data/(r["scene"]+"_"+str(r["row_index"]))
        rgb=np.array(Image.open(folder/"stay.png").convert("RGB"))
        arr=np.load(folder/"stay.npz")
        mask=arr["predicted_mask"];d=arr["depth"]
        assert digest(rgb.tobytes())==r["source_rgb"] and digest(mask.tobytes())==r["source_mask"]
        h,w=d.shape
        assert (w,h)==(640,480)
        fy=fx=w/(2*np.tan(np.deg2rad(79)/2))
        cx,cy=w/2,h/2
        d=filter_depth((np.clip(d,.5,5)-.5)/4.5,blur_type=None)*4.5+.5
        seg=sam(rgb,device="cpu",verbose=False)[0]
        merged=np.zeros((h,w),dtype=np.int32)
        if seg.masks:
            for i,m in enumerate(seg.masks.data.cpu().numpy()):
                merged[m]=i+1
        yy,xx=np.indices((h,w),dtype=np.float32)
        xyz=np.stack([(xx-cx)/fx*d,(yy-cy)/fy*d,d],axis=-1)
        valid=(d>0)&(d<5)
        keys=np.zeros((h,w,3),dtype=np.float32)
        vols,dens={},{}
        k=0
        for z,n in enumerate((1,2,4)):
            for y in range(n):
                for x in range(n):
                    ys=slice(y*h//n,(y+1)*h//n)
                    xs=slice(x*w//n,(x+1)*w//n)
                    keys[ys,xs,z]=k
                    cloud=xyz[ys,xs][valid[ys,xs]]
                    try: volume=ConvexHull(cloud).volume if len(cloud)>=4 else 0.
                    except QhullError:volume=0.
                    vols[k]=volume
                    dens[k]=len(cloud)/volume if volume>0 else 0.
                    k+=1
        nums=st.instance_num(keys,torch.tensor(merged))
        _,angle=st.compute_confidence_from_depth_torch(torch.from_numpy(d.astype(np.int32)),fx,fy,cx,cy,
                     device="cpu",without_depth=True)
        winners=[st.get_scene_level_score(keys,nums,vols,angle),st.get_area_level_score(keys,nums,vols,dens,angle),
                 st.get_objects_level_score(keys,nums,dens,angle)]
        output={}
        for name,(ids,quality) in zip(("scene","area","object"),winners):
            ids=ids.numpy()[mask]
            output[name]=dict(tile_counts={str(int(i)):int((ids==i).sum()) for i in np.unique(ids)},
                grid_counts=[int((ids==0).sum()),int(((ids>0)&(ids<5)).sum()),int((ids>=5).sum())],
                zero_quality_pixels=int((quality.numpy()[mask]==0).sum()))
        put(a.out/(r["row_sha256"]+".json"),dict(scene=r["scene"],category=r["category"],row_sha256=r["row_sha256"],
            candidate_pixels=int(mask.sum()),sam2_instances=len(seg.masks) if seg.masks else 0,
            mask_pixels_with_valid_projected_depth=int((valid&mask).sum()),
            cuda_available=torch.cuda.is_available(),wall_s=time.monotonic()-case_start,fields=output))
    put(a.out/"complete.json",dict(n=len(cases),wall_s=time.monotonic()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("data","features","out"):p.add_argument("--"+n,type=Path,required=True)
    run(p.parse_args())
