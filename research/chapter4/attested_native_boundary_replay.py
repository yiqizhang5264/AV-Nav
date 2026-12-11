"""Offline integration replay through actual BaseObjectNavPolicy._update_object_map, without navigation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from attested_write import install,contour
from attested_history import CASES


def run(root,research,mode,out):
    import random
    run=research/"experiments/aa_wave1_20261203_01"
    paths=json.loads((run/"arms/ep83_A0/historical_runtime.json").read_bytes())["paths"]
    sys.path[:0]=[str(run/"runtime"),*filter(None,paths)]
    from vlfm.policy.base_objectnav_policy import BaseObjectNavPolicy
    from vlfm.vlm.openai_api import OpenAI_API
    from vlfm.vlm.sam import MobileSAMClient
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
    from vlfm.vlm.detections import ObjectDetections
    import torch
    out.mkdir(parents=True,exist_ok=False)
    cases=root/"review_reuse_cameras01";qdir=root/"review_reuse_verification01/calls"
    context={}
    def predict(self,rgb):
        d=SimpleNamespace(boxes=context["box"][None],logits=[context["score"]],phrases=[context["phrase"]])
        stairs=SimpleNamespace(boxes=[],logits=[],phrases=[])
        d.num_detections=1
        return d,stairs
    def segment(self,rgb,box):
        if not np.allclose(box,np.asarray(context["box"])*[640,480,640,480]):
            raise RuntimeError("Wrong recorded target box")
        return context["mask"]
    def review(self,rgb,phrase):
        if not np.array_equal(rgb,contour(context["rgb"],context["mask"])) or phrase!=context["phrase"]:
            raise ValueError("Unregistered replay request")
        context["queries"]+=1
        return context["outcome"]
    BaseObjectNavPolicy._get_object_detections=predict
    MobileSAMClient.segment_bbox=segment
    OpenAI_API.detection_refinement=review
    install(out,mode=="attested")
    class Policy:
        _get_object_detections=BaseObjectNavPolicy._get_object_detections
        too_offset=BaseObjectNavPolicy.too_offset
    output=[]
    for idx,(scene,num,cat) in CASES.items():
        source=json.loads(next(cases.glob(f"*_{scene}_{num}.json")).read_bytes())
        p=Policy()
        p._cur_floor_index=0
        p.fist_detect=True
        p.double_detect=False
        p._use_vqa=True
        p._target_object={"tv_monitor":"tv","sofa":"couch","bed":"bed"}[cat]
        p._object_map=ObjectPointCloudMap(5)
        p._object_map.reset()
        p._mobile_sam=object.__new__(MobileSAMClient)
        p.openai_client=object.__new__(OpenAI_API)
        results=[]
        for branch in ("original_review","unreviewed_write"):
            b=source["branches"][branch]
            q=json.loads(next(qdir.glob(f"*_{scene}_{num}_{branch}.json")).read_bytes())
            path=cases/(scene+"_"+str(num))
            rgb=cv2.cvtColor(cv2.imread(str(path/(branch+".png"))),cv2.COLOR_BGR2RGB)
            with np.load(path/(branch+".npz")) as z:
                depth=z["depth"]
                mask=z["predicted_mask"].astype(np.uint8)
            if hashlib.sha256(rgb.tobytes()).hexdigest()!=b["rgb_sha256"]:
                raise ValueError("Historical RGB mismatch")
            if not np.array_equal(mask.shape,depth.shape):
                raise ValueError("Invalid depth frame")
            p._num_steps=b["t"]
            d=b["detections"][0];phrase=p._target_object
            context.update(mask=mask,rgb=rgb,phrase=phrase,box=np.array(d["xyxy"])/[640,480,640,480],
                           score=d["confidence"],queries=0,
                           outcome="yes" if branch=="original_review" else q["parsed"])
            raw=np.clip((depth-.5)/4.5,0,1)
            w,x,y,z=b["rotation"]
            if b["pitch"]!=0:raise ValueError("Only registered level images are covered")
            basis=np.array([[0,0,-1],[-1,0,0],[0,1,0]])
            tf=np.eye(4);tf[:3,:3]=basis@Rotation.from_quat([x,y,z,w]).as_matrix()@basis.T
            tf[:3,3]=basis@np.array(b["position"])
            p._observations_cache={"robot_xy":tf[:2,3]}
            focal=320/np.tan(np.deg2rad(79/2))
            np.random.seed(0);random.seed(0);torch.manual_seed(0)
            BaseObjectNavPolicy._update_object_map(p,rgb,raw,tf,.5,5.,focal,focal)
            results.append(dict(branch=branch,t=b["t"],model_calls=context["queries"],native_fist_detect=p.fist_detect,
                cloud_nonempty=bool(p._object_map.has_object(p._target_object)),
                actual_source_decision_or_cached_endpoint=context["outcome"],reference_seed=q["seed"]))
        output.append(dict(uid=source["uid"],arms=results))
    (out/"results.json").write_text(json.dumps(output,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("live",type=Path);p.add_argument("research",type=Path)
    p.add_argument("mode",choices=["shadow","attested"]);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.live,a.research,a.mode,a.out)
