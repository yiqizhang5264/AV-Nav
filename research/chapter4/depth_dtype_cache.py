"""Extract the native pre-update semantic inputs for the controlled depth replay."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from voxel_context_source import HISTORICAL, POLICY, digest, literal_priors, put


def main(a):
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                      OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    # Bounded CPU use is shared fairly with the running natural trajectories.
    allowed=sorted(os.sched_getaffinity(0))
    group=allowed[4*a.worker:4*a.worker+4]
    if group:os.sched_setaffinity(0,group)
    os.chdir(POLICY);sys.path[:]=[str(POLICY),*filter(None,json.loads(HISTORICAL.read_text())["paths"])]
    import numpy as np
    import torch
    import cv2
    from PIL import Image
    from lavis.models import load_model_and_preprocess
    from ultralytics import SAM
    from vlfm.mapping.openfusion.slam import VLSLAM
    cv2.setNumThreads(1);torch.set_num_threads(2)
    queue=json.loads(a.cases.read_text())
    jobs=[(r,view) for fold in ("fit","development") for r in queue[fold] for view in ("stay","left")]
    jobs=jobs[a.worker::a.workers]
    a.out.mkdir(exist_ok=True,parents=True)
    m,vis,txt=load_model_and_preprocess("clip_feature_extractor",model_type="ViT-B-32",is_eval=True,device=torch.device("cpu"))
    sam=SAM(str(POLICY/"data/sam2.1_b.pt"))
    shim=SimpleNamespace(sam2_model=sam)
    priors=literal_priors(POLICY/"vlfm/policy/itm_policy.py")
    with torch.inference_mode():
        texts=sorted({p for v in priors.values() for g in v["attributes"] for p in g})
        text_feat=m.extract_features({"text_input":txt["eval"](texts)}).float().numpy()
        np.savez(a.out/("text_"+str(a.worker)+".npz"),text=np.array(texts),features=text_feat)
        for r,view in jobs:
            pref=a.out/(r["row_sha256"]+"_"+view)
            if pref.with_suffix(".json").exists():continue
            t=time.monotonic()
            rgb=np.array(Image.open(Path(r["source_dir"])/(view+".png")).convert("RGB"))
            if view=="stay" and digest(rgb.tobytes())!=r["source_rgb"]:raise ValueError("Source image changed")
            # Use the exact deployed crop/instance entrypoint including its ndarray color conventions.
            v=VLSLAM.get_pyramid_clip_embedding(shim,[rgb],vis["eval"],txt["eval"],m,clip_devices=torch.device("cpu"))[0]
            features=v["mebbedings"].detach().cpu().numpy()
            assert features.shape==(21,512)
            np.savez_compressed(pref.with_suffix(".npz"),features=features,instance_map=v["object_mask"].numpy(),
                                patch_keys=v["embedding_keys"].astype(np.uint8))
            put(pref.with_suffix(".json"),dict(fold=r["fold"],uid=r["row_sha256"],view=view,
                rgb_sha256=digest(rgb.tobytes()),native_path=str(POLICY),workers=a.workers,
                allowed_cpus=sorted(os.sched_getaffinity(0)),cuda=torch.cuda.is_available(),wall_s=time.monotonic()-t))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("cases","out"):p.add_argument("--"+n,type=Path,required=True)
    for n in ("worker","workers"):p.add_argument("--"+n,type=int,required=True)
    main(p.parse_args())
