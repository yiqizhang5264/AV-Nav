"""Replay the frozen seeded top-contour reviewer for all achieved weak and strong registered branches."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from expanded_reviews import HELPER_SHA,WIRE_SHA,NativeTransport,endpoint,load_helper
from lockbox_top_reviews import verify_record
from masked_view_updates import digest,dump,require
from view_seed_stability import SeededTransport


def run(a):
    seal=json.loads((a.rendered/"complete.json").read_bytes())
    raw=(a.rendered/"outcomes.jsonl").read_bytes()
    require(digest(raw)==seal["sha"],"incomplete rendered views")
    protocol=json.loads((a.rendered/"protocol.json").read_bytes())
    plan=json.loads((a.locked/"locked.json").read_bytes())
    require(protocol["choices_sha"]==plan["choices_sha"],"changed locked actuator commands")
    a.out.mkdir(exist_ok=True)
    for name in ("requests","reviews","masks"):(a.out/name).mkdir(exist_ok=True)
    rules=dict(choices_sha=plan["choices_sha"],render_sha=seal["sha"],seed=173,
               eligibility="Each physically achieved top mask eliciting a real detection, including scores below .80; treat missing/empty/missed actual positions separately.",
               helpers=HELPER_SHA,wire=WIRE_SHA)
    if (a.out/"protocol.json").exists():
        require(json.loads((a.out/"protocol.json").read_bytes())==rules,"review configuration changed")
    else:dump(a.out/"protocol.json",rules)
    helper=load_helper(a.helper,"shared_native_173",HELPER_SHA)
    wire=load_helper(a.deployment/"vlm/server_wrapper.py","verified_native_173_wire",WIRE_SHA)
    reviewer,parser=helper.native(a.deployment);reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    tx=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",a.out/"requests",a.caches,a.lock,False)
    state=Counter();views=[]
    for case in map(json.loads,raw.splitlines()):
        k=case["row_sha256"];alias=protocol["aliases"][case["category"]]
        for arm,b in case["branches"].items():
            vfile=a.out/"reviews"/(k+"_"+arm+".json")
            if vfile.is_file():v=json.loads(vfile.read_bytes())
            else:
                ticket=dict(row_sha256=k,arm=arm,box_index=0,roles=["all_registered_reached_top"])
                if b["achieved"]:
                    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(tx,173)))
                    v=endpoint(ticket,case,a.rendered,reviewer,tx,alias,wire,17662,a.out,False)
                else:v=dict(**ticket,status="unreached",achieved=False,rgb_sha256=b["rgb_sha256"])
                v.update(seed=173);dump(vfile,v)
            require(v["row_sha256"]==k and v["arm"]==arm and v["seed"]==173,"wrong review cached")
            if v["status"] in ("reviewed","empty_mask"):
                verify_record(v,a.rendered,case,reviewer,helper,alias,a.out/"requests",173)
            state[v["status"]]+=1;views.append(v)
    index=a.out/"decisions.jsonl";data="".join(json.dumps(v,sort_keys=True,allow_nan=False)+"\n" for v in views).encode()
    if index.exists():require(index.read_bytes()==data,"changed reviewed table")
    else:index.write_bytes(data)
    if not (a.out/"complete.json").is_file():
        dump(a.out/"complete.json",dict(n=len(views),status=state,sha256=digest(data),unique_requests=len({v["request_sha256"] for v in views if v["status"]=="reviewed"}),
            cache_reused=sum(bool(v.get("cache_origin")) for v in views),actual_provider_calls=sum(v["status"]=="reviewed" and not v.get("cache_origin") and not v.get("cached",False) for v in views)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("rendered","locked","out","deployment","helper","lock"):p.add_argument(name,type=Path)
    p.add_argument("--caches",nargs="*",type=Path,default=[])
    run(p.parse_args())
