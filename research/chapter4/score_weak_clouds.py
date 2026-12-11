"""Join actual weak-contour reviews to the native returned point and calibrated physical mesh identity."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from source_pair import digest,save


def result(trials):
    if {t["seed"] for t in trials}!={0,1,2} or len(trials)!=3:raise ValueError("Missing or duplicate seed")
    roles=[t["point_identity"] if t["reason"]!="no_point" else "no_point" for t in trials]
    if len(set(roles))!=1:return "unstable_or_unresolved"
    val=roles[0]
    if val in ("unknown","no_point"):return val
    if len({q.get("surface_id") for q in trials})!=1:return "unstable_or_unresolved"
    return val


def run(source,out):
    if not (source/"complete.json").exists():raise ValueError("Incomplete mesh binding")
    out.mkdir(exist_ok=False,parents=True)
    overall={};checks={}
    for fold in ("fit288","dev60","new407"):
        z=json.loads((source/(fold+"_mesh_receipt.json")).read_text())
        p=Path(z["folder"])/"points.jsonl"
        if digest(p)!=z["points_sha"]:raise ValueError("Physical scoring changed")
        groups=defaultdict(list)
        for q in map(json.loads,p.open()):
            groups[q["row_sha256"],q["arm"],q["branch"]].append(q)
        counts=defaultdict(Counter)
        src=source/fold/"endpoints.jsonl"
        if digest(src)!=json.loads((source/fold/"completed.json").read_text())["output_sha"]:
            raise ValueError("Changed native endpoints")
        with (out/(fold+".jsonl")).open("x") as f:
            for e in map(json.loads,src.open()):
                uid,arm=e["row_sha256"],e["arm"]
                strata=["all","weak" if e["weak"] else "strong"]
                row={k:e[k] for k in ("row_sha256","scene","category","row_index","arm","weak","score","review","original_endpoint","legal_id","action_count","saturation")}
                row["physical"]={}
                for br in ("native","without_near_gate"):
                    seeds=groups.pop((uid,arm,br))
                    tag=result(seeds)
                    row["physical"][br]=dict(tag=tag,identities=[(q["seed"],q["point_identity"],q.get("surface_id"),q["reason"]) for q in seeds])
                    for st in strata:
                        prefix="/".join([arm,st,br])
                        counts[prefix][tag]+=1
                        counts[prefix+"/qwen_"+e["review"]][tag]+=1
                        counts[prefix+"/mask_"+e["original_endpoint"]][tag]+=1
                f.write(json.dumps(row,allow_nan=False)+"\n")
        if groups:raise ValueError("Unattributed physical records")
        overall[fold]=counts;checks[fold]=dict(source=digest(src),mesh=digest(p))
    save(out/"summary.json",dict(folds=overall,checks=checks,code=digest(Path(__file__)),
        denominator="Each achieved, nonempty, reviewed endpoint is one opportunity. Count all three seeds once per camera, mixing seeds is unresolved. Source weak or strong refers to the local endpoint score; forward score need not match the starting score. An unreviewed/no cue/blocked/full-monocular row is preserved separately in original completed counts.",
        classification="same_legal means specifically same legal instance as the source (start mask). legal_source_unresolved, other_legal if present, and nonlegal/other named surfaces retained separately. Point identity is compared with a physical mesh under the same camera and distinct-episode scene calibration. No point is different from point of unresolved physical identity."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.source,a.out)
