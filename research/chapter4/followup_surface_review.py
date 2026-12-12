"""Test whether a further ordinary view provides confirmation of a contested surface."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import time
from source_pair import ROOT,digest,save
from summarize_review_transfer import GROUPS


def read(p):
    return json.loads(p.read_text())


def register(base,out):
    out.mkdir(exist_ok=False,parents=True)
    census=base/"review_transfer_census01/rows.json"
    paired={r["uid"]:r for r in read(census) if r.get("decisions",{}).get("native_surface",{}).get("calls")}
    if len(paired)!=121:
        raise ValueError("Changed frozen requery population")
    old={}
    for g,(reg,cam,_,_) in GROUPS.items():
        for i,q in enumerate(read(base/reg/"physical_registration.json")["rows"]):
            uid=q["uid"]
            old[uid]=(q,base/cam/f"{i:03d}_{uid.replace(':','_')}.json",g)
    timeline=ROOT/"diagnostics/module_events_02/timeline.jsonl.gz"
    enrolled=[];scheduled=[]
    with gzip.open(timeline,"rt") as f:
        for trajectory in map(json.loads,f):
            uid=trajectory["episode_uid"]
            if uid not in paired:continue
            q,original,fold=old[uid];b=read(original);t=q["following"]["t"]
            if b["status"]!="bound_pair" or b["branches"]["unreviewed_write"]["t"]!=t:raise ValueError(uid)
            steps=trajectory["rows"]
            row=dict(uid=uid,t=t,original_endpoint_sha=digest(original),source_rgb=b["branches"]["unreviewed_write"]["rgb_sha256"],
                     source_depth=b["branches"]["unreviewed_write"]["depth_sha256"],group=fold,
                     original_success=q["success"],first_followup_review=paired[uid]["after"],role=paired[uid]["after"]["role"])
            if t+3<len(steps) and all(x["action"]!=0 for x in steps[t:t+3]):
                row["status"]="scheduled"
                scheduled.append(dict(uid=uid,scene=q["scene"],category=q["category"],success=q["success"],
                   source=dict(t=t,action_line=steps[t]["action_line"],mode=steps[t]["mode"]),
                   following=dict(t=t+3,action_line=steps[t+3]["action_line"],mode=steps[t+3]["mode"],gap=3)))
            else:
                row["status"]="original_ended_before_followup"
            enrolled.append(row)
    if len(enrolled)!=121:raise ValueError("Missing timelines")
    save(out/"enrollment.json",enrolled)
    save(out/"physical_registration.json",dict(rows=scheduled,all=121,census=digest(census),code=digest(Path(__file__)),
         design="Include every one of the 121 counterfactual source-to-write pairs where the frozen filtered-depth/flat-height rule requested a new review at B. The observed answer at B is used only for stratification, never to select timelines. Render B and B+3 original actions; require original B-camera RGB and depth hash from the first study. Three actions is a prespecified short comparison from the existing camera bank. If originally terminal earlier, preserve outcome and mark missing. Require a unique original strong YOLO mask per view for this probe; report no/ambiguous and binding failures. Reuse fixed SAM, 173 Qwen and bidirectional native surface association. No additional movement is mandated in the deployed method. Fixed original actions at B may depend on accepting its original cloud, so the comparison tests availability of later evidence on the original route, not the outcome of deferring a candidate in closed loop."))


def score(base,reg,cams,reviews,spatial,out):
    out.mkdir(exist_ok=False,parents=True)
    plan=read(reg/"physical_registration.json");allrows=read(reg/"enrollment.json")
    save(out/"design.json",dict(enrollment=digest(reg/"enrollment.json"),plan=digest(reg/"physical_registration.json"),
         scope="Recovery of an originally vetoed matched mask requires the same official instance at B+3, fresh affirmative and native two-way 3D support. Wrong readmission means a supported affirmative on a zero overlap endpoint after a zero overlap veto. Other changes, unobserved cases and responses at originally accepted B are recorded separately. One unique strong mask at both frames required; multiple masks cannot establish a unique association in this test."))
    while not (spatial/"summary.json").exists():time.sleep(8)
    table={c["uid"]:c for c in allrows}
    aggregate=defaultdict(Counter)
    for i,c in enumerate(plan["rows"]):
        uid=c["uid"];r=table[uid];name=f"{i:03d}_{uid.replace(':','_')}.json"
        camera=read(cams/name);rev=read(reviews/"reviews"/name);s=read(spatial/name)
        if rev["source_sha"]!=digest(cams/name) or s["review_sha"]!=digest(reviews/"reviews"/name):raise ValueError(uid)
        r["status"]=camera["status"]
        if camera["status"]=="bound_pair":
            current=camera["branches"]["original_review"]
            if current["rgb_sha256"]!=r["source_rgb"] or current["depth_sha256"]!=r["source_depth"]:
                r["status"]="B_camera_changed"
                continue
            label=rev["labels"]["original_review"]
            if label!=r["first_followup_review"]:
                # The earlier record also includes the named dominant category. Verify the common fields.
                old=r["first_followup_review"]
                if (label["role"],label["instance"],label["dominant_id"],label["answer"])!=(old["role"],old["legal_instance"],old["id"],old["answer"]):
                    r["status"]="B_mask_or_review_changed";continue
            later=rev["labels"]["unreviewed_write"]
            supported=s["flat"]["same"]
            same=label["instance"] is not None and label["instance"]==later["instance"]
            r.update(later=later,supported=supported,same_matched_instance=same,
                     confirmed=bool(supported and later["answer"]=="yes"))
    for r in allrows:
        key=r["first_followup_review"]["answer"]+"/"+r["role"]
        v=aggregate[key];v["enrolled"]+=1;v[r["status"]]+=1
        if "confirmed" in r:
            v["supported"]+=int(r["supported"]);v["affirmative"]+=int(r["later"]["answer"]=="yes")
            v["affirmative_and_supported"]+=int(r["confirmed"])
            v["same_legal_instance_affirmed_with_support"]+=int(r["confirmed"] and r["same_matched_instance"])
            v["affirmed_zero_with_support"]+=int(r["confirmed"] and r["later"]["role"]=="zero")
    save(out/"rows.json",allrows)
    save(out/"summary.json",dict(enrolled=len(allrows),scheduled=len(plan["rows"]),counts=aggregate))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    r=sub.add_parser("register")
    for n in ("base","out"):r.add_argument(n,type=Path)
    s=sub.add_parser("score")
    for n in ("base","reg","cams","reviews","spatial","out"):s.add_argument(n,type=Path)
    a=p.parse_args()
    if a.cmd=="register":register(a.base,a.out)
    else:score(a.base,a.reg,a.cams,a.reviews,a.spatial,a.out)
