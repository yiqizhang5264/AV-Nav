"""Join every registered physical view and its one original confirmation to source-instance identity."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from expanded_review_effects import classify
from masked_view_updates import semantic_truth


def digest(data):return hashlib.sha256(data).hexdigest()


def run(base,out):
    src=base/"endpoints"; qbase=base/"confirmations"; decision=base/"locked"
    done=json.loads((src/"complete.json").read_bytes())
    finish=json.loads((qbase/"complete.json").read_bytes())
    lock=json.loads((decision/"locked.json").read_bytes())
    tables={}
    for key,path,signed in (("render",src/"outcomes.jsonl",done["sha"]),("review",qbase/"decisions.jsonl",finish["sha256"]),
                            ("plan",decision/"choices.jsonl",lock["choices_sha"])):
        data=path.read_bytes()
        if digest(data)!=signed:raise ValueError("altered "+key+" table")
        tables[key]=[json.loads(s) for s in data.splitlines()]
    reviewed={(q["row_sha256"],q["arm"]):q for q in tables["review"]}
    if len(reviewed)!=len(tables["review"]):raise ValueError("duplicate physical confirmation record")
    registered={x["row_sha256"]:x for x in tables["plan"]}
    counters=Counter();allrows=[];seen=set()
    for case in tables["render"]:
        k=case["row_sha256"];branches=case["branches"]
        if set(branches)!=set(registered[k]["commands"]):raise ValueError("missing requested camera")
        det=branches.get("stay",{}).get("detections",[])
        reference=semantic_truth(det[0]) if det else ("unknown",None)
        index={}
        for arm,b in branches.items():
            review=reviewed[k,arm];seen.add((k,arm))
            if review["rgb_sha256"]!=b["rgb_sha256"] or b["commands"]!=registered[k]["commands"][arm]:
                raise ValueError("wrong camera or predicted actuator sequence")
            t=semantic_truth(b["detections"][0]) if b["detections"] else ("unknown",None)
            tr=classify(reference,t)
            score=b["detections"][0]["confidence"] if b["detections"] else None
            verdict=review["parsed"] if review.get("parse_ok") and review["status"]=="reviewed" else (
                    "invalid" if review["status"]=="reviewed" else review["status"])
            accept=bool(b["achieved"] and verdict=="yes")
            entry=dict(arm=arm,commands=b["commands"],achieved=b["achieved"],motion_actions=len(b["motions"]),
                translation_m=sum(m["moved_m"] for m in b["motions"]),rotations=sum(a in (2,3) for a in b["commands"]),
                collisions=sum(m["collision"] for m in b["motions"]),score=score,review_result=verdict,
                actual_review=int(review["status"]=="reviewed"),request_sha=review.get("request_sha256"),top_truth=t,
                source_relative_identity=tr,force_review_accepted=accept,
                native_accepted=bool(accept and score is not None and score>=.80),
                verified_same=bool(accept and tr=="same_legal"),accepted_other_or_new_legal=bool(accept and tr in ("different_legal","legal_source_uncertain")),
                accepted_zero_legal_overlap=bool(accept and tr=="no_legal_overlap"),
                accepted_ambiguous=bool(accept and tr in ("ambiguous_partial_overlap","unknown")),
                source_instance_measured_pixels=(b["near_surface"]["legal_measurable_pixels"].get(str(reference[1])) if reference[1] is not None else None),
                near_surface=b["near_surface"])
            index[arm]=entry;counters["views"]+=1;counters["reviews"]+=entry["actual_review"]
            if not b["achieved"]:counters["unreached"]+=1
        allrows.append(dict(row_sha256=k,scene=case["scene"],row_index=case["row_index"],category=case["category"],
                            source_truth=reference,controls=registered[k]["controls"],views=index))
    if set(reviewed)!=seen or {x["row_sha256"] for x in allrows}!=set(registered):
        raise ValueError("unjoined or missing original record")
    out.mkdir(exist_ok=False)
    file=out/"view_evidence.jsonl"
    with file.open("x",encoding="utf8") as f:
        for x in allrows:f.write(json.dumps(x,allow_nan=False)+"\n")
    (out/"complete.json").write_text(json.dumps(dict(rows=len(allrows),counts=counters,sha=digest(file.read_bytes()),
        source_sha=lock["source_sha"],choices_sha=lock["choices_sha"],render_sha=done["sha"],review_sha=finish["sha256"]),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.base,a.out)
