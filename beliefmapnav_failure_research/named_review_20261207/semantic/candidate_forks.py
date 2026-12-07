"""Measure segmentation and optional visual verification on genuine recovered and matched positive boxes."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def method(path,cls,name,env):
    code=ast.parse(path.read_text())
    q=next(x for x in code.body if isinstance(x,ast.ClassDef) and x.name==cls) if cls else code
    fn=next(n for n in q.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),env)
    return env[name]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","run","det","dino","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--qwen-port",type=int)
    a=p.parse_args()
    wave=a.root/"experiments/aa_wave1_20261203_01"
    hist=json.loads((wave/"arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    meta=json.loads((wave/"services/sam.json").read_text())
    wp=Path(meta["weight"])
    sv=wp.parents[1]
    sys.path[:]=[str(sv),*[s for s in hist if s]]
    import cv2
    import numpy as np
    import re
    from vlfm.vlm import sam
    from vlfm.vlm.server_wrapper import image_to_str,str_to_image
    assert sha(wp)=="6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
    assert sha(Path(sam.__file__))==meta["module_sha256"]
    deployed=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b/vlfm")
    path=deployed/"policy/base_objectnav_policy.py"
    env=dict(cv2=cv2,np=np,re=re)
    offset=method(path,"BaseObjectNavPolicy","too_offset",env)
    parse=method(path,None,"parse_vqa_binary_answer",env)
    detections=[json.loads(s) for s in (a.det/"detections.jsonl").read_text().splitlines()]
    pairs=[json.loads(s) for s in (a.dino/"pairs.jsonl").read_text().splitlines()]
    selected=[("bxsVRursffK:51",200,"bean bag chair .",253),("bxsVRursffK:95",70,"bean bag chair .",253),
              ("XB4GS9ShBRE:23",350,"chair .",None),("bxsVRursffK:19",40,"chair .",318)]
    if a.qwen_port:
        from openai import OpenAI
        import httpx
        assert a.qwen_port==18460
        spec=importlib.util.spec_from_file_location("frozen_qwen",deployed/"vlm/openai_api.py")
        api=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
        q=api.OpenAI_API.__new__(api.OpenAI_API)
        timeout=httpx.Timeout(150.,connect=3.)
        q.gpt_client=OpenAI(api_key="local",base_url=f"http://127.0.0.1:{a.qwen_port}/v1",
                            timeout=timeout,max_retries=0,http_client=httpx.Client(trust_env=False,timeout=timeout))
        q.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}},"max_tokens":256}
        q.model="Qwen/Qwen3.5-9B"
    sam_model=sam.MobileSAM(str(wp))
    a.out.mkdir(exist_ok=False,parents=True)
    for uid,t,prompt,desired in selected:
        candidate=next(r for r in detections if (r["uid"],r["t"])==(uid,t))
        comparison=next(r for r in pairs if (r["uid"],r["t"])==(uid,t))
        proposal=next(r["raw"] for r in comparison["results"] if r["prompt"]==prompt)
        name=candidate["stem"]
        rgb=cv2.cvtColor(cv2.imread(str(a.run/"frames"/(name+".png"))),cv2.COLOR_BGR2RGB)
        target_mask=cv2.imread(str(a.run/"frames"/(name+"_mask.png")),cv2.IMREAD_UNCHANGED)
        h,w=target_mask.shape
        if desired is None:
            desired=next(r["hits"] for r in comparison["results"] if r["prompt"]==prompt)[0]
        expected=target_mask==desired
        variants=[]
        # Apply the original segmenter per predicted box. Choice of evaluated box is labelled oracle when multi-box.
        for rect,tag,logit in zip(proposal["boxes"],proposal["phrases"],proposal["logits"]):
            if tag!=prompt.removesuffix(" .") or logit<.4:
                continue
            box=(np.asarray(rect)*np.array([w,h,w,h])).tolist()
            binary=sam_model.segment_bbox(str_to_image(image_to_str(rgb,quality=90)),box).astype(np.uint8)
            intersect=int((binary.astype(bool)&expected).sum())
            union=int((binary.astype(bool)|expected).sum())
            variants.append((intersect/union if union else 0.,binary,tag,logit,box))
        iou,binary,tag,confidence,box=max(variants,key=lambda v:v[0])
        c,_=cv2.findContours(binary,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        annotated=cv2.drawContours(rgb.copy(),c,-1,(255,0,0),2)
        rec=dict(uid=uid,t=t,requested=prompt,target_instance=desired,raw_phrase=tag,original_class_gate=tag=="chair",
                 tested_boxes=len(variants),box_selection="highest true-instance SAM IoU among tested boxes",
                 box=box,confidence=confidence,target_px=int(expected.sum()),mask_px=int(binary.sum()),
                 mask_iou=iou,too_offset=offset(None,binary),annotated_sha=hashlib.sha256(annotated.tobytes()).hexdigest())
        cv2.imwrite(str(a.out/(name+"_annotated.png")),cv2.cvtColor(annotated,cv2.COLOR_RGB2BGR))
        if a.qwen_port:
            # Explicit alias-to-category mapping for the two beanbag probes; no relabeling of historical data.
            answer=q.detection_refinement(annotated,"chair")
            try:
                dec=parse(answer)
            except ValueError:
                dec="no (deployment fallback for unparsable response)"
            rec.update(vqa_raw=answer,vqa_decision=dec,probe_vqa_category="chair",completion_cap=256)
        with (a.out/"records.jsonl").open("a") as f:
            print(json.dumps(rec),file=f)
    (a.out/"meta.json").write_text(json.dumps({"sam_weights":sha(wp),"sam_module":sha(Path(sam.__file__)),
        "vqa_code":sha(deployed/"vlm/openai_api.py"),"deployment_policy":sha(path),"self":sha(Path(__file__)),"qwen_port":a.qwen_port}))


if __name__=="__main__":
    main()
