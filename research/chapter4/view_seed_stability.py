"""Replicate original contour prompts at matched input hashes and prespecified sampler seeds."""
import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path
from types import SimpleNamespace

from expanded_reviews import HELPER_SHA, WIRE_SHA, load_helper, NativeTransport, endpoint
from masked_view_updates import dump,require,digest


SEEDS=(173,419,811)


class SeededTransport:
    def __init__(self,base,seed):
        self.base=base
        self.seed=seed

    def create(self,**kwargs):
        require("seed" not in kwargs,"already seeded sender")
        return self.base.create(**kwargs,seed=self.seed)


def readl(p):
    return list(map(json.loads,p.read_bytes().splitlines()))


def select_case(case,eligible):
    box=case["branches"]["stay"]["detections"][0]["xyxy"]
    center="left" if (box[0]+box[2])/2<=320 else "right"
    shortest=min(len(case["branches"][arm]["motions"]) for arm in eligible)
    roles=defaultdict(list)
    for arm,role in (("stay","source"),("forward","forward"),(center,"fixed_rotation")):
        roles[arm].append(role)
    for arm in eligible:
        if len(case["branches"][arm]["motions"])==shortest:roles[arm].append("tied_shortest_pilot_accept")
    return dict(roles)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","deployment","helper","lock","out"):p.add_argument(name,type=Path)
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    traces=readl(a.root/"ch4_m3_cross_case_table_20261212_a/case_views.jsonl")
    inputs={}
    for fold,run,original_panel in (("fit","f288","ch4_m3_expanded_review_20261212_a"),("dev","g60","ch4_m3_g60_review_20261212_a")):
        src=a.root/("ch4_source_views_20261211_"+run);panel=a.root/original_panel
        trials={r["row_sha256"]:r for r in readl(src/"outcomes.jsonl")}
        proto=json.loads((src/"protocol.json").read_bytes())
        pilots={}
        for prev in (panel,a.root/("ch4_m3_crossing_"+run+"_20261212_a")):
            for f in (prev/"reviews").glob("*.json"):
                r=json.loads(f.read_bytes());pilots[r["row_sha256"],r["arm"],r["box_index"]]=r
        records=defaultdict(list)
        for r in traces:
            k=r["row_sha256"]
            if k not in trials or r["box_index"]!=0:continue
            if r["arm"]=="stay" and r["qwen"]=="no" and r["historical_iou_with_source_instance"]>=.5:
                records[k]=[t["arm"] for t in traces if t["row_sha256"]==k and t["box_index"]==0 and
                             t["reached"] and t["native_detect_and_review"] and t["historical_iou_with_source_instance"]>=.5]
        if fold=="fit":
            bad=[r for r in readl(panel/"paired_effects/paired_decisions.jsonl") if r["method"]=="two_route" and
                 r["state"]=="review_yes" and r["truth"]=="no_legal_overlap"]
            control=min(r["row_sha256"] for r in bad)
            records[control]=[r["arm"] for r in bad if r["row_sha256"]==control and r["selected_idx"]==0]
        for k,eligible in records.items():
            case=trials[k]
            for arm,roles in select_case(case,eligible).items():
                old=pilots[k,arm,0];inputs[k,arm]=dict(case=case,arm=arm,roles=roles,src=src,old=old,alias=proto["aliases"][case["category"]],
                                                    stratum="negative_control" if fold=="fit" and k==control else "correct_crossing_"+fold)
    specs=[]
    for (k,arm),i in inputs.items():
        old=i["old"]
        specs.append(dict(row_sha256=k,arm=arm,roles=i["roles"],stratum=i["stratum"],row_index=i["case"]["row_index"],
                          scene=i["case"]["scene"],rgb_sha256=old["rgb_sha256"],jpeg_sha256=old.get("jpeg_sha256"),
                          prompt_sha256=old.get("prompt_sha256"),pilot_status=old["status"],
                          pilot_verdict=old.get("parsed") if old.get("parse_ok") else None))
    freeze=dict(seeds=list(SEEDS),panel=specs,source_hash=digest((a.root/"ch4_m3_cross_case_table_20261212_a/case_views.jsonl").read_bytes()),
                rule="All source-Qwen-NO legal crossing cases; source, direct, fixed and all shortest verified same-instance native-gate reaches. Negative control first fit hash among two-route erroneous additions. Same pixels and prompts; vary only seed.")
    if a.prepare:
        a.out.mkdir(parents=True,exist_ok=False)
        for name in ("requests","reviews","masks"): (a.out/name).mkdir()
        dump(a.out/"prespecified.json",freeze)
        print("frozen",len(specs),"views");return
    require(json.loads((a.out/"prespecified.json").read_bytes())==freeze,"panel not frozen")
    helper=load_helper(a.helper,"native_qwen_stability",HELPER_SHA)
    wire=load_helper(a.deployment/"vlm/server_wrapper.py","native_stability_wire",WIRE_SHA)
    reviewer,parser=helper.native(a.deployment)
    transport=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",a.out/"requests",[],a.lock,False)
    reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    done=[]
    for seed in SEEDS:
        reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(transport,seed)))
        for n,sp in enumerate(specs):
            k,arm=sp["row_sha256"],sp["arm"];v=inputs[k,arm]
            path=a.out/"reviews"/f"{seed}_{n:03d}.json"
            if path.exists():
                ans=json.loads(path.read_bytes())
            else:
                ans=endpoint(dict(row_sha256=k,arm=arm,box_index=0,roles=sp["roles"]),v["case"],v["src"],
                             reviewer,transport,v["alias"],wire,17662,a.out,False)
                for name in ("rgb_sha256","jpeg_sha256","prompt_sha256"):
                    require(ans.get(name)==sp.get(name),"changed original input "+name)
                ans.update(seed=seed,stratum=v["stratum"],native_gate_passed=bool(ans["status"]=="reviewed"
                           and ans["score"]>=.8 and ans["parse_ok"] and ans["parsed"]=="yes"))
                dump(path,ans)
            done.append(ans)
    counts=Counter(x["status"] for x in done)
    dump(a.out/"completed.json",dict(counts=counts,n=len(done),distinct_requests=len({x["request_sha256"] for x in done if x["status"]=="reviewed"})))
    print("completed",len(done),dict(counts))


if __name__=="__main__":
    main()
