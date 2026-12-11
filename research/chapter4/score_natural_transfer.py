"""Measure native single-contour reviews and paired decisions on natural, bound historical sources."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from lock_query_motion import MODEL
from query_motion_policy import ARMS,REFERENCE,utility
from score_source_review import assess,bootstrap,identity
from source_or_forward_review import ALIASES,DEPLOYED
from source_pair import digest,save


def run(a):
    import fcntl
    if not a.source.joinpath("plan.json").exists():raise FileNotFoundError(a.source/"plan.json")
    plan=json.loads((a.source/"plan.json").read_text())
    if plan["model"]!=MODEL or len(plan["ids"])!=40:raise ValueError("Unexpected registrations")
    a.out.mkdir(exist_ok=True,parents=True)
    g=(a.out/"worker.lock").open("a");fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name in ("requests","masks","calls","episodes"):(a.out/name).mkdir(exist_ok=True)
    commit=subprocess.check_output(["git","-C",str(a.library),"rev-parse","HEAD"],text=True).strip()
    if not commit.startswith("b93fcea"):raise ValueError("Wrong native transport")
    sys.path.insert(0,str(a.library))
    from expanded_reviews import HELPER_SHA,WIRE_SHA,NativeTransport,endpoint,load_helper
    from lockbox_top_reviews import verify_record
    from view_seed_stability import SeededTransport
    helper=load_helper(a.helper,"natural_transfer_native",HELPER_SHA)
    wire=load_helper(DEPLOYED/"vlm/server_wrapper.py","natural_transfer_wire",WIRE_SHA)
    reviewer,parser=helper.native(DEPLOYED)
    reviewer.model=helper.MODEL
    reviewer.request_kwargs={"extra_body":{"chat_template_kwargs":{"enable_thinking":False}}}
    caches=sorted({*a.runs.glob("ch4_*/requests"),*a.source.parent.glob("*/requests")}-{a.out/"requests"})
    tx=NativeTransport(helper,parser,"http://127.0.0.1:17660/v1",a.out/"requests",caches,
                       a.runs/"ch4_20261211_split/offline_qwen_serial.lock",False)
    spec=a.out/"design.json"
    design=dict(source=digest(a.source/"plan.json"),code=digest(Path(__file__)),model=MODEL,seed=173,
        outcome="Source-or-1-step frozen action utility, plus observed after 1,3,6 unmodified historical actions. All registered rows and paired costs. Missing or unbound camera flagged. Separate legal instance recognition and actual original history outcome. No treatment terminal efficacy.")
    if not spec.exists():save(spec,design)
    if json.loads(spec.read_text())!=design:raise ValueError("Changed analysis design")
    rows=[]
    totals=defaultdict(Counter)
    for i,uid in enumerate(plan["ids"]):
        name=f"{i:03d}_{uid.replace(':','_')}.json"
        path=a.source/name
        while not path.is_file():time.sleep(5)
        row=json.loads(path.read_text())
        label=row["status"]
        if uid!=row["uid"]:raise ValueError("Source enrollment changed")
        calls={}
        observed={}
        if row["acquired"]:
            f=a.source/uid.replace(":","_")/"frozen.json"
            if digest(f)!=row["frozen_sha"]:raise ValueError("Frozen decision changed")
            for arm,branch in row["branches"].items():
                if not row["full_legal_inventory"]:
                    for det in branch["detections"]:
                        if identity(det)[0]=="zero":
                            # The physical record retains all known IDs. An incomplete inventory
                            # cannot certify a negative label for this decision analysis.
                            det["gt"]=[]
                path_call=a.out/"calls"/(uid.replace(":","_")+"_"+arm+".json")
                entry=dict(row_sha256=row["row_sha256"],arm=arm,box_index=0,roles=["natural_weak_opportunity"])
                if not path_call.exists():
                    reviewer.gpt_client=SimpleNamespace(chat=SimpleNamespace(completions=SeededTransport(tx,173)))
                    if branch["achieved"]:
                        q=endpoint(entry,row,a.source,reviewer,tx,ALIASES[row["category"]],wire,17662,a.out,False)
                    else:q=dict(**entry,status="unreached",rgb_sha256=branch["rgb_sha256"])
                    save(path_call,dict(q,seed=173))
                q=json.loads(path_call.read_text())
                if q["seed"]!=173 or q["rgb_sha256"]!=branch["rgb_sha256"]:raise ValueError("Review source changed")
                if q["status"] in ("reviewed","empty_mask"):
                    verify_record(q,a.source,row,reviewer,helper,ALIASES[row["category"]],a.out/"requests",173)
                calls[arm]=q
                if arm.startswith("original"):
                    orig=branch["detections"][0] if branch["detections"] else None
                    true_id=identity(orig) if orig else ("missing",None)
                    observed[arm]=dict(achieved=branch["achieved"],commands=branch["commands"],
                        legal_group=true_id[0],id=true_id[1],score=orig["confidence"] if orig else None,
                        measured_query=q.get("parsed"),reached_with_native_score=bool(branch["achieved"] and orig and orig["confidence"]>=.8),
                        source_instance=identity(row["branches"]["stay"]["detections"][0])[1])
        results={m:assess(row,calls,m) for m in ARMS}
        for m in ("rgbd","score","no_features"):
            method=row["choices"][m] if row["acquired"] else "native_stay"
            results[m]=results[method].copy()
        for m,z in results.items():
            z["utility"]=utility(z)
            totals[m].update(z)
        item=dict(uid=uid,scene=row["scene"],category=row["category"],status=label,source_sha=digest(path),
            results=results,choices=row.get("choices"),t=row.get("source_t"),original=observed,
            full_legal_inventory=row["full_legal_inventory"],original_success=row["original_success"],original_spl=row["original_spl"])
        dest=a.out/"episodes"/name
        if dest.exists():
            if json.loads(dest.read_text())!=item:raise ValueError("Existing natural score changed")
        else:save(dest,item)
        rows.append(item)
    counts=Counter(r["status"] for r in rows)
    ci={m:{k:bootstrap(rows,m,REFERENCE,k) for k in ("correct","any_legal","zero","calls","cost","utility")} for m in totals}
    save(a.out/"summary.json",dict(registered=len(rows),status=counts,totals=totals,
        intervals_including_nonobservations_as_zero=ci,unknown_trajectories=len(rows)-counts["no_eligible_cue"]-counts["bound"],
        incomplete_legal_inventories=[r["uid"] for r in rows if not r["full_legal_inventory"]],
        source=digest(a.source/"plan.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("runs","source","library","helper","out"):p.add_argument(n,type=Path)
    run(p.parse_args())
