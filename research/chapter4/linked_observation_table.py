"""Join physically measured RGB-D pairs to source identity and observed verifier reports."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

from source_pair import digest,save

ORIGINAL_SHA="543a4590e475d123f46dfc1f777ee0b485cfbe39e14d07aee9308dd891deebfd"


def source_identity(detections):
    values=[g["mask_iou"] for g in detections[0]["gt"]]
    if max(values)>=.5:
        return 1
    return 0 if max(values)==0 else None


def signal(branch,label):
    if not branch["achieved"] or not branch["detections"]:
        return None
    if branch["detections"][0]["confidence"]<.8:
        return "weak"
    return label["measured_review"] or "invalid"


def run(source,labels_path,helper,out):
    if digest(helper)!=ORIGINAL_SHA:
        raise ValueError("Source-only physical association implementation differs")
    sys.path.insert(0,str(helper.parent))
    spec=importlib.util.spec_from_file_location("fixed_source_history",helper)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    v=json.loads(labels_path.read_text())
    if "records" in v:
        labels={r["row_sha256"]:r["labels"] for r in v["records"] if r["acquired"]}
        want=v["source_sha"]
    else:
        labels=v["labels"]
        want=v["endpoint_file_sha"]
    if want!=digest(source/"outcomes.jsonl"):
        raise ValueError("Verifier table and measured frames differ")
    protocol=json.loads((source/"protocol.json").read_text())
    refs={r["row_sha256"]:r for r in protocol["samples"]}
    result=[]
    start=time.monotonic()
    for line in (source/"outcomes.jsonl").open():
        r=json.loads(line)
        uid=r["row_sha256"]
        item={k:r[k] for k in ("scene","row_sha256","category","row_index","acquired")}
        if r["acquired"]:
            row=refs[uid]
            b=r["branches"]["stay"]
            item.update(source_label=source_identity(b["detections"]),source_signal=signal(b,labels[uid]["stay"]),
                        source_score=b["detections"][0]["confidence"])
            points=module.measured_cloud(source,r,"stay",row)
            actions={}
            for action,branch in r["branches"].items():
                target=signal(branch,labels[uid][action])
                different=branch["rgb_sha256"]!=b["rgb_sha256"]
                ab=ba=0.
                if target and different and points is not None:
                    other=module.measured_cloud(source,r,action,row)
                    ab,ba=module.overlap(points,other)
                linked=min(ab,ba)>=.10 and max(ab,ba)>=.30
                # One kept observation per materially new view of the same measured surface.
                eligible=bool(target in ("yes","no","weak") and different and linked and 1-ba>=.10)
                actions[action]=dict(signal=target,informative=eligible,linked=linked,changed_rgb=different,
                                     projected_support=r["frozen_ranks"]["scores"][action],
                                     source_supported=ab,endpoint_supported=ba,commands=len(branch["commands"]))
            item["views"]=actions
        result.append(item)
    if set(refs)!={r["row_sha256"] for r in result} or len(result)!=len(refs):
        raise ValueError("Incomplete registered population")
    save(out,dict(source_sha=want,helper_sha=ORIGINAL_SHA,verifier_table_sha=digest(labels_path),
                  fold=sorted({r["fold"] for r in refs.values()}),elapsed_s=time.monotonic()-start,rows=result))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("source","labels","helper","output"):
        ap.add_argument(n,type=Path)
    args=ap.parse_args()
    run(args.source,args.labels,args.helper,args.output)
