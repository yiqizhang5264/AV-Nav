"""Archive every real reached top-box >= 0.80 without exposing holdout answers to selection."""
import argparse
import ast
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np

from expanded_reviews import HELPER_SHA, WIRE_SHA, NativeTransport,endpoint,load_helper
from masked_view_updates import digest,dump,require
from view_seed_stability import SeededTransport


LOCKED=dict(expected_n=407,eligible="all reached camera endpoints including stay, top target-class box at score >= 0.80",
            score_cutoff=.80,seed=173,privileged_selection=False,views_per_source="entire fixed command pool",
            verifier="deployed one-view single contour; same Qwen prompt and JPEG",
            fold_disclosure="no label, success, category or view comparison until downstream pose selection is frozen")


def aliases_for(protocol,prior):
    aliases=protocol.get("aliases")
    if aliases is None:
        collector=Path(protocol["collector"])
        require(digest(collector.read_bytes())==protocol["collector_sha256"],"changed collection source")
        blocks=ast.parse(collector.read_text()).body
        matches=[n.value for n in blocks if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="ALIASES" for t in n.targets)]
        require(len(matches)==1,"could not recover unique deployed class aliases")
        value=matches[0]
        if isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=="dict" and not value.args:
            aliases={kw.arg:ast.literal_eval(kw.value) for kw in value.keywords}
        else:
            aliases=ast.literal_eval(value)
    for path in prior:
        old=json.loads(path.read_bytes())
        if "aliases" in old:require(aliases==old["aliases"],"new aliases differ from historical class prompts")
    return aliases


def panel(source,prior):
    protocol=json.loads((source/"protocol.json").read_bytes())
    trials={r["row_sha256"]:r for r in map(json.loads,(source/"outcomes.jsonl").read_bytes().splitlines())}
    ids={r["row_sha256"] for r in protocol["samples"]}
    require(len(trials)==len(ids)==LOCKED["expected_n"] and set(trials)==ids=={r["row_sha256"] for r in protocol["samples"]},
            "source completeness or identity mismatch")
    require(json.loads((source/"complete.json").read_bytes())["n"]==len(ids),"unclosed source")
    pose=lambda r:(r["scene"],tuple(r["start_position"]),tuple(r["start_rotation"]))
    poses={pose(row) for row in protocol["samples"]}
    for prev in prior:
        old=json.loads(prev.read_bytes())["samples"]
        require(ids.isdisjoint(r["row_sha256"] for r in old),"previous source row re-used")
        require(poses.isdisjoint(map(pose,old)),"previous exact starting pose re-used")
    selected=[]
    for k in sorted(trials):
        tr=trials[k]
        for arm,branch in tr.get("branches",{}).items():
            dets=branch["detections"]
            if branch["achieved"] and dets and dets[0]["confidence"]>=LOCKED["score_cutoff"]:
                selected.append(dict(row_sha256=k,arm=arm,box_index=0,roles=["all_reached_high_top"]))
    return trials,protocol,selected


class Capture:
    def __init__(self):self.body=None

    def create(self,**kwargs):
        kwargs.update(kwargs.pop("extra_body",{}))
        self.body=kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Answer: no"))])


def verify_record(view,root,case,reviewer,helper,alias,request_dir,seed=LOCKED["seed"]):
    arm=view["arm"];b=case["branches"][arm];folder=root/(case["scene"]+"_"+str(case["row_index"]))
    rgb=cv2.cvtColor(cv2.imread(str(folder/(arm+".png"))),cv2.COLOR_BGR2RGB)
    with np.load(folder/(arm+".npz"),allow_pickle=False) as z:
        mask=z["predicted_mask"].astype(np.uint8)
        require(digest(z["depth"].tobytes())==b["depth_sha256"],"independent depth SHA mismatch")
    require(digest(rgb.tobytes())==b["rgb_sha256"]==view["rgb_sha256"] and digest(mask.tobytes())==view["mask_sha256"],
            "independent source comparison failed")
    if not mask.any():
        require(view["status"]=="empty_mask","empty mask was reviewed");return
    require(view["status"]=="reviewed","missing review despite mask")
    contours,_=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    image=rgb.copy();cv2.drawContours(image,contours,-1,(255,0,0),2)
    ok,encoded=cv2.imencode(".jpg",cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    require(ok,"independent JPEG failed")
    capture=Capture()
    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(capture,seed)))
    reviewer.detection_refinement(image,alias)
    body=capture.body;contents=body["messages"][0]["content"]
    jpeg=base64.b64decode(contents[1]["image_url"]["url"].split(",",1)[1],validate=True)
    key=digest(json.dumps([helper.REVISION,helper.API_SHA,helper.POLICY_SHA,body],sort_keys=True).encode())
    request=json.loads((request_dir/(key+".json")).read_bytes())
    require(body["seed"]==seed and key==request["request_sha256"]==view["request_sha256"]
            and encoded.tobytes()==jpeg and digest(jpeg)==view["jpeg_sha256"]==request["jpeg_sha256"]
            and digest(contents[0]["text"].encode())==view["prompt_sha256"]==request["prompt_sha256"],
            "independent serialized request mismatch")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("source","out","deployment","helper","lock"):ap.add_argument(n,type=Path)
    ap.add_argument("--prior",nargs="+",type=Path,required=True)
    ap.add_argument("--prepare",action="store_true")
    a=ap.parse_args()
    if a.prepare:
        a.out.mkdir(parents=True,exist_ok=False)
        for n in ("requests","reviews","masks"): (a.out/n).mkdir()
        dump(a.out/"preregistration.json",dict(**LOCKED,source=str(a.source),prior_protocols={str(p):digest(p.read_bytes()) for p in a.prior}))
        print("prespecified",LOCKED["expected_n"],"prefixes; seeded single-contour protocol");return
    reg=json.loads((a.out/"preregistration.json").read_bytes())
    require(all(reg[k]==v for k,v in LOCKED.items()) and reg["source"]==str(a.source)
            and reg["prior_protocols"]=={str(p):digest(p.read_bytes()) for p in a.prior},"changed protocol")
    while not all((a.source/name).is_file() for name in ("complete.json","frozen_predictions_ready.json")):
        time.sleep(12)
    trials,protocol,selected=panel(a.source,a.prior)
    aliases=aliases_for(protocol,a.prior)
    frozen=dict(source_data_sha256=digest((a.source/"outcomes.jsonl").read_bytes()),
                source_protocol_sha256=digest((a.source/"protocol.json").read_bytes()),
                upstream_lock_sha256=digest((a.source/"frozen_predictions_ready.json").read_bytes()),
                candidate_records=selected)
    frozen_path=a.out/"frozen_panel.json"
    if frozen_path.exists():require(json.loads(frozen_path.read_bytes())==frozen,"changed source panel")
    else:dump(frozen_path,frozen)
    helper=load_helper(a.helper,"lockbox_original_helper",HELPER_SHA)
    wire=load_helper(a.deployment/"vlm/server_wrapper.py","lockbox_wire",WIRE_SHA)
    reviewer,parser=helper.native(a.deployment)
    transport=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",a.out/"requests",[],a.lock,False)
    reviewer.model=helper.MODEL;reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    records=[]
    for n,entry in enumerate(selected):
        tr=trials[entry["row_sha256"]];path=a.out/"reviews"/f"{n:06d}.json"
        if path.exists():r=json.loads(path.read_bytes())
        else:
            reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(transport,LOCKED["seed"])))
            r=endpoint(entry,tr,a.source,reviewer,transport,aliases[tr["category"]],wire,17662,a.out,False)
            r["seed"]=LOCKED["seed"];dump(path,r)
        require(all(r[k]==entry[k] for k in entry) and r["seed"]==LOCKED["seed"],"changed trial metadata")
        records.append(r)
    ledger=hashlib.sha256()
    for r in records:
        c=trials[r["row_sha256"]]
        verify_record(r,a.source,c,reviewer,helper,aliases[c["category"]],a.out/"requests")
        ledger.update(json.dumps(r,sort_keys=True).encode()+b"\n")
    finish=dict(n_sources=len(trials),n_endpoint_records=len(selected),n_verified=len(records),
                unique_requests=len({r["request_sha256"] for r in records if "request_sha256" in r}),
                technical_status=Counter(r["status"] for r in records),panel_sha256=digest(frozen_path.read_bytes()),
                archive_sha256=ledger.hexdigest(),response_disclosure="sealed")
    done=a.out/"sealed.json"
    if done.exists():require(json.loads(done.read_bytes())==finish,"changed sealed archive")
    else:dump(done,finish)
    print("sealed technical records",len(records),"for",len(trials),"source episodes")


if __name__=="__main__":main()
