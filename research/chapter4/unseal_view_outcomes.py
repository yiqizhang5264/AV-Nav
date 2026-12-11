"""Score the immutable, pre-action choices against all measured views after their lock."""
import argparse
from collections import Counter
import json
from pathlib import Path

from paired_value import outcome
from source_pair import digest, save
from value_report import report
from verified_endpoints import label


def unseal(source, archive, frozen, registration, output):
    pred = json.loads(frozen.read_text())
    lock = json.loads(registration.read_text())
    if digest(frozen) != lock["choices_sha256"] or pred["model_sha"] != lock["model_sha256"]:
        raise ValueError("Choices or frozen model do not match experiment lock")
    seal = json.loads((archive/"sealed.json").read_text())
    panel = json.loads((archive/"frozen_panel.json").read_text())
    if (digest(archive/"frozen_panel.json") != seal["panel_sha256"] or
            digest(source/"protocol.json") != pred["protocol_sha"] or
            panel["source_protocol_sha256"] != pred["protocol_sha"] or
            digest(source/"outcomes.jsonl") != panel["source_data_sha256"]):
        raise ValueError("Changed endpoints or protocol")
    calls = {}
    for i,r in enumerate(panel["candidate_records"]):
        v=json.loads((archive/"reviews"/f"{i:06d}.json").read_text())
        if v["seed"]!=173 or any(v[k]!=r[k] for k in ("arm","row_sha256","box_index")):
            raise ValueError("Incorrect measured review")
        key=(v["row_sha256"],v["arm"])
        if key in calls:
            raise ValueError("Duplicate review")
        calls[key]=v
    rows = list(map(json.loads,(source/"outcomes.jsonl").read_text().splitlines()))
    uids = [r["row_sha256"] for r in rows]
    if len(uids)!=len(set(uids)) or len(uids)!=seal["n_sources"]:
        raise ValueError("Incomplete endpoint population")
    labels = {}
    additional = []
    counts=Counter()
    for r in rows:
        if not r["acquired"]:
            continue
        uid = r["row_sha256"]
        results = {}
        for action, branch in r["branches"].items():
            call = calls.get((uid,action))
            if call is not None and call["status"]=="empty_mask":
                y,_=outcome(r["branches"]["stay"]["detections"][0]["gt"],branch)
                entry=dict(endpoint="invalid/"+y,raw_value=0,measured_review="invalid",request_sha=None)
            else:
                entry=label(r,action,calls,source)
            results[action]=dict(entry,planned_actions=len(branch["commands"]))
        yes={a for a,e in results.items() if e["endpoint"]=="same_legal"}
        cheap=bool(yes & {"stay","forward"})
        counts["reached_and_target_confirmed_any_camera"]+=bool(yes)
        counts["reached_and_target_confirmed_stay_or_forward"]+=cheap
        if yes and not cheap:
            additional.append(dict(scene=r["scene"],category=r["category"],row_index=r["row_index"],
                                   uid=uid,cameras=sorted(yes)))
        labels[uid]=results
    stats={}
    for mode,records in pred["predictions"].items():
        if len(records)!=len(rows) or {r["row_sha256"] for r in records}!=set(uids):
            raise ValueError("Changed prediction population")
        for item in records:
            if item["acquired"] != (item["row_sha256"] in labels):
                raise ValueError("Changed source trigger")
            if item["acquired"]:
                item["labels"]=labels[item["row_sha256"]]
                if item["source_verdict"] != item["labels"]["stay"]["measured_review"]:
                    raise ValueError("Previously disclosed source verdict disagrees with sealed archive")
        stats[mode]=report(records)
    save(output,dict(choices_sha=digest(frozen),release_sha=digest(registration),panel_sha=seal["panel_sha256"],
                     endpoint_file_sha=digest(source/"outcomes.jsonl"),cohort_relation=pred["relation"],
                     summary=stats,oracle=dict(counts),special_only=additional,labels=labels))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("source","archive","choices","registration","output"):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    unseal(args.source,args.archive,args.choices,args.registration,args.output)
