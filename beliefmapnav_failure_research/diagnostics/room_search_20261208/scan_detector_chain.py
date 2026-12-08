"""Run the original YOLO-to-DINO fallback on every angle. Verify chronological retained proposals."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["root","scan","out"]:p.add_argument(k,type=Path)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--diagnostic-suffix",action="store_true",help="Use the corrected DINO caption for the registered views containing at least 100 target pixels.")
    a=p.parse_args()
    r=a.root;deploy=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    hist=json.loads((r/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    sys.path[:]=[str(deploy),str(r/"checkout/beliefmapnav_failure_research/scripts"),str(r/"named_review_20261207/semantic"),*[s for s in hist if s]]
    import cv2
    import httpx
    import numpy as np
    import re
    import requests
    from openai import OpenAI
    from vlfm.vlm.openai_api import OpenAI_API
    from vlfm.vlm.server_wrapper import image_to_str,str_to_bool_arr
    from candidate_forks import method
    from probe_action_geometry import checksum
    session=requests.Session(); session.trust_env=False
    def post(endpoint,data):
        res=session.post("http://127.0.0.1:"+endpoint,json=data,timeout=(3,60));res.raise_for_status()
        return res.json()
    policy=deploy/"vlfm/policy/base_objectnav_policy.py"
    if a.verify:
        timeout=httpx.Timeout(590.,connect=4.)
        client=OpenAI_API.__new__(OpenAI_API)
        client.model="Qwen/Qwen3.5-9B";client.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
        client.gpt_client=OpenAI(api_key="local",base_url="http://127.0.0.1:16660/v1",max_retries=0,
                                 timeout=timeout,http_client=httpx.Client(trust_env=False,timeout=timeout))
        parse=method(policy,None,"parse_vqa_binary_answer",dict(re=re))
        records=json.loads((a.out/"detections.json").read_text())["rows"]
        for v in records:
            candidates=v["retained"]
            if not candidates:continue
            if len(candidates)!=1:
                raise RuntimeError("Multi-box visual selection must be reproduced")
            box=candidates[0]
            name=v["stem"]+"_"+str(0)
            rgb=cv2.cvtColor(cv2.imread(str(a.out/(name+"_contour.png"))),cv2.COLOR_BGR2RGB)
            assert hashlib.sha256(rgb).hexdigest()==box["contour_sha"]
            ans=client.detection_refinement(rgb,"toilet")
            try:dec=parse(ans)
            except ValueError:dec="no"
            with (a.out/"verifications.jsonl").open("a") as f:
                print(json.dumps(dict(stem=v["stem"],t=v["t"],model=client.model,port=16660,answer=ans,decision=dec,
                                      too_offset=box["too_offset"],contour_sha=box["contour_sha"],
                                      score=box["score"],overlaps=box["overlaps"],code_sha=checksum(deploy/"vlfm/vlm/openai_api.py"))),file=f)
            print(v["stem"],dec,flush=True)
        return
    a.out.mkdir(parents=True,exist_ok=False)
    offset=method(policy,"BaseObjectNavPolicy","too_offset",dict(cv2=cv2,np=np))
    rec=[]
    for n in [91,50]:
        dataset=json.loads((a.scan/f"p53SfW6mjZe_{n}.json").read_text())
        for o in dataset["rows"]:
            if a.diagnostic_suffix and o["pixels"]<100:
                continue
            stem=o["stem"];f=a.scan/"frames"
            rgb=cv2.cvtColor(cv2.imread(str(f/(stem+".png"))),cv2.COLOR_BGR2RGB)
            gt=cv2.imread(str(f/(stem+"_mask.png")),cv2.IMREAD_UNCHANGED)
            assert hashlib.sha256(rgb).hexdigest()==o["sha256"]["rgb"] and int(np.count_nonzero(gt))==o["pixels"]
            h,w=gt.shape;wire=image_to_str(rgb,quality=90)
            raw=post("16684/yolov7",dict(image=wire))
            def boxes(data,thr):
                return [(float(sc),(np.asarray(bb)*[w,h,w,h]).tolist()) for bb,cl,sc in zip(data["boxes"],data["phrases"],data["logits"]) if cl=="toilet" and sc>=thr]
            yr=boxes(raw,.0)
            kept=boxes(raw,.8)
            fallback=not kept
            if fallback:
                caption="toilet ." if a.diagnostic_suffix else "toilet"
                raw=post("14181/gdino",dict(image=wire,caption=caption));kept=boxes(raw,.4)
            item=dict(stem=stem,t=o["t"],episode=n,gt_pixels=o["pixels"],raw_yolo=yr,used_bare_dino=fallback and not a.diagnostic_suffix,
                      dino_caption=caption if fallback else None,retained=[])
            for i,(score,bb) in enumerate(kept):
                rawmask=post("16683/mobile_sam",dict(image=wire,bbox=bb))
                mask=str_to_bool_arr(rawmask["cropped_mask"],gt.shape).astype(np.uint8)
                c,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
                contour=cv2.drawContours(rgb.copy(),c,-1,(255,0,0),2)
                assert cv2.imwrite(str(a.out/f"{stem}_{i}_contour.png"),cv2.cvtColor(contour,cv2.COLOR_RGB2BGR))
                assert cv2.imwrite(str(a.out/f"{stem}_{i}_mask.png"),mask)
                overlap={}
                x,y,x2,y2=np.rint(bb).astype(int)
                for sid in np.unique(gt):
                    if not sid:continue
                    truth=gt==sid;yy,xx=np.where(truth)
                    gx,gy,gr,gb=xx.min(),yy.min(),xx.max()+1,yy.max()+1
                    inter=max(0,min(gr,x2)-max(gx,x))*max(0,min(gb,y2)-max(gy,y))
                    union=(gr-gx)*(gb-gy)+(x2-x)*(y2-y)-inter
                    intr=np.count_nonzero(truth&(mask!=0))
                    overlap[int(sid)]=dict(box_iou=float(inter/union),mask_iou=float(intr/np.count_nonzero(truth|(mask!=0))),
                                          mask_precision=float(intr/max(1,np.count_nonzero(mask))))
                item["retained"].append(dict(score=score,bbox=bb,too_offset=bool(offset(None,mask)),overlaps=overlap,
                                             contour_sha=hashlib.sha256(contour).hexdigest(),mask_pixels=int(mask.sum())))
            rec.append(item)
    with (a.out/"detections.json").open("x") as f:
        json.dump(dict(yolo_port=16684,dino_port=14181,sam_port=16683,thresholds=[.80,.40],diagnostic_suffix=a.diagnostic_suffix,
                       rows=rec,script_sha=checksum(Path(__file__))),f,indent=2)
    print([(v["stem"],v["retained"]) for v in rec if v["retained"]],flush=True)


if __name__=="__main__":
    main()
