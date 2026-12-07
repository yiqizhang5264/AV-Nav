"""Test the actual worker DINO client and active historical service with paired bare/suffixed captions."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","run","det","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--service-pid",type=int,required=True)
    a=p.parse_args()
    wave=a.root/"experiments/aa_wave1_20261203_01"
    run_paths=json.loads((wave/"arms/ep83_A0/historical_runtime.json").read_text())["paths"]
    deployed=Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    sys.path[:]=[str(deployed),*[s for s in run_paths if s]]
    import cv2
    import numpy as np
    import requests
    from vlfm.vlm import grounding_dino as dino
    from vlfm.vlm import server_wrapper as wire
    assert Path(dino.__file__).resolve()==(deployed/"vlfm/vlm/grounding_dino.py").resolve()
    assert Path(wire.__file__).resolve()==(deployed/"vlfm/vlm/server_wrapper.py").resolve()
    proc=Path("/proc")/str(a.service_pid)
    env=[s.split(b"=",1)[1].decode() for s in (proc/"environ").read_bytes().split(b"\0") if s.startswith(b"PYTHONPATH=")][0]
    cmd=[t.decode() for t in (proc/"cmdline").read_bytes().split(b"\0") if t]
    assert cmd[cmd.index("--port")+1]=="14181" and "av_nav.dino_service" in cmd
    cwd=(proc/"cwd").resolve()
    service=next(f for base in [cwd,*env.split(":")] for f in [Path(base)/"av_nav/dino_service.py"] if f.is_file())
    model_file=Path(cmd[cmd.index("--weights")+1]).resolve()
    log=(proc/"fd/1").resolve()
    days=Counter()
    for l in log.open(errors="replace"):
        match=re.search(r"\[(\d+/Nov/2026) [^]]+\].*\"POST /gdino HTTP/1.1\" (\d+)",l)
        if match:
            days[" ".join(match.groups())]+=1
    client=dino.GroundingDINOClient(port=14181)
    a.out.mkdir(exist_ok=False,parents=True)
    os.chdir(a.out)
    assert client.url=="http://localhost:14181/gdino"
    original_post=requests.post
    captured=[]
    def audit_post(url,**kwargs):
        assert url==client.url
        payload=kwargs["json"]
        captured.append([payload["caption"],hashlib.sha256(payload["image"].encode()).hexdigest()])
        return original_post(url,**kwargs)
    wire.requests.post=audit_post
    provenance=dict(client=str(dino.__file__),wire=str(wire.__file__),service=str(service),service_pid=a.service_pid,cmd=cmd,service_cwd=str(cwd),
        process_start=subprocess.check_output(["ps","-p",str(a.service_pid),"-o","lstart="],text=True).strip(),
        history_month_http=days,service_log=str(log),service_file_mtime=service.stat().st_mtime,
        service_commit=subprocess.check_output(["git","-C",str(service.parents[1]),"rev-parse","HEAD"],text=True).strip(),
        file_sha={str(f):sha(f) for f in [Path(__file__),Path(dino.__file__),Path(wire.__file__),service,model_file,cwd/"groundingdino/util/inference.py",a.det/"detections.jsonl"]},
        box_threshold=.4,text_threshold=.75,client_min_confidence=.4)
    (a.out/"meta.json").write_text(json.dumps(provenance,indent=2))
    items=[json.loads(l) for l in (a.det/"detections.jsonl").read_text().splitlines()]
    for i,x in enumerate(items):
        stem=x["stem"]
        im=cv2.cvtColor(cv2.imread(str(a.run/"frames"/(stem+".png"))),cv2.COLOR_BGR2RGB)
        assert x["frame_sha256"]==sha(a.run/"frames"/(stem+".png"))
        base=x["category"]
        prompts=[base,base+" ."]
        if i%2:
            prompts.reverse()
        if x["prompt_comparison"]:
            prompts+=["bean bag chair","bean bag chair .","bean bag .","beanbag .","pouf ."]
        results=[]
        captured.clear()
        h,w=im.shape[:2]
        for prompt in prompts:
            raw=client.predict(im,caption=prompt)
            assert captured[-1][0]==prompt
            data=raw.to_json()
            hit=set()
            for bb,logit,phrase in zip(data["boxes"],data["logits"],data["phrases"]):
                if phrase!=prompt.removesuffix(" .") or logit<.4:
                    continue
                x0,y0,x1,y1=np.rint(np.asarray(bb)*[w,h,w,h]).astype(int)
                x0,x1=np.clip([x0,x1],0,w)
                y0,y1=np.clip([y0,y1],0,h)
                for sid,(b0,c0,b1,c1) in x["bounds"].items():
                    area=max(0,min(x1,b1)-max(x0,b0))*max(0,min(y1,c1)-max(y0,c0))
                    union=(x1-x0)*(y1-y0)+(b1-b0)*(c1-c0)-area
                    if union>0 and area/union>=.5:
                        hit.add(int(sid))
            results.append(dict(prompt=prompt,raw=data,hits=sorted(hit)))
        assert len(captured)==len(prompts) and len({h for _,h in captured})==1
        with (a.out/"pairs.jsonl").open("a") as f:
            print(json.dumps(dict(uid=x["uid"],t=x["t"],control=x["control"],branch=x["branch"],stem=x["stem"],base=base,prompts=prompts,transport_image_sha256=captured[0][1],
                original_yolo_kept=x["primary"]["kept"],baseline_accepted=x["final_boxes"],baseline_hits=x["legal_instance_hits"],
                results=results)),file=f)
    print("done",len(items),flush=True)


if __name__=="__main__":
    main()
