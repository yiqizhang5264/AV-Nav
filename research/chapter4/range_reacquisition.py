"""Audit verified reacquisition of a same-instance surface after an in-front native range-cap point."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


SIMPLE = {
    "stay": ("stay",),
    "one_forward": ("forward",),
    "long_forward": ("ahead2_aim","ahead4_aim"),
    "rotate": ("left","right"),
    "diagonal": ("diagonal_left","diagonal_right"),
    "side": ("side_left2_aim","side_left4_aim","side_right2_aim","side_right4_aim"),
    "retreat": ("retreat2_aim","retreat4_aim"),
}
GROUPS = dict(SIMPLE)
current = ()
for name in ("stay","one_forward","long_forward","rotate","diagonal","side","retreat"):
    current += SIMPLE[name]
    GROUPS["through_"+name]=current
ALL = current
FOLDS = {"fit288":("f288","fit288"),"dev60":("g60","dev60"),"new407":("h407","new407_b")}


def rows(path):
    with path.open() as file:
        return [json.loads(line) for line in file]


def qualification(points, threshold):
    def flags(p):
        z=p.get("camera_z_m")
        ref=p.get("sensor_z_m")
        mesh=p.get("mesh_z_m")
        at=z is not None and (math.isclose(z,5.,abs_tol=1e-4) if threshold==5. else z>=threshold)
        metrics=at and all(v is not None and math.isfinite(v) and v>0 for v in (ref,mesh))
        infront=metrics and min(ref-z,mesh-z)>.05 and abs(ref-mesh)<=.05
        strict=infront and p.get("pose_calibrated") and p.get("independent_calibrated") and (
            p.get("surface_identity")=="same_legal" and p.get("homogeneous_pixels")==p.get("neighborhood_pixels"))
        return dict(flag=bool(at),range=bool(infront),strict=bool(strict),
                    flagged_valid=bool(at and p["point_identity"]=="same_legal"))
    results=[flags(p) for p in points]
    return {k:sum(bool(r[k]) for r in results) for k in results[0]}


def action_info(arm,end,review,points,threshold):
    ds=end["detections"]
    score=ds[0]["confidence"] if ds else None
    measured=review is not None and points is not None
    if measured:
        if not end["achieved"] or score is None or score<.8:
            raise ValueError("unexpected reviewed camera eligibility")
        valid=[p["point_identity"]=="same_legal" and p.get("camera_z_m") is not None and
               p["camera_z_m"]<threshold-(1e-4 if threshold==5. else 0.) for p in points]
    else:
        valid=[]
    return dict(arm=arm,achieved=end["achieved"],score=score,
                original_endpoint=review.get("original_endpoint") if measured else None,
                review=review.get("review") if measured else None,same_under_limit_seed_count=sum(valid),
                accepted=bool(measured and review["review"]=="yes" and review["original_endpoint"]=="same_legal" and all(valid)),
                actions=len(end["commands"]),turns=sum(a in (2,3) for a in end["commands"]),
                distance_m=sum(x["moved_m"] for x in end["motions"]),review_query=int(measured))


def run(root,geom,out):
    out.mkdir(exist_ok=False)
    registrations=[]; subjects=[]; summary={}
    for fold,(tail,attempt) in FOLDS.items():
        dataset=root/("ch4_source_views_20261211_"+tail)
        source=rows(dataset/"outcomes.jsonl")
        epfile=root/"ch4_live_20261211_a"/("cloud_handoff_"+fold)/"endpoints.jsonl"
        reviews={(r["row_sha256"],r["arm"]):r for r in rows(epfile)}
        raw=defaultdict(dict)
        for p in rows(geom/attempt/"points.jsonl"):
            if p["branch"]=="native":
                raw[p["row_sha256"],p["arm"]][p["seed"]]=p
        if set(reviews)!=set(raw) or any(set(v)!={0,1,2} for v in raw.values()):
            raise ValueError("incomplete or excess native points")
        points={k:[v[s] for s in (0,1,2)] for k,v in raw.items()}
        for threshold in (5.,4.75):
            key=f"{fold}/{threshold}"
            counts=Counter(); groups=defaultdict(Counter); pool2cost=defaultdict(list)
            for r in source:
                counts["registered"]+=1
                if not r["acquired"]:
                    continue
                counts["acquired"]+=1
                uid=r["row_sha256"]
                if set(r["branches"])!=set(ALL):
                    raise ValueError("incomplete action design")
                q=reviews.get((uid,"stay"))
                if q is None:
                    continue
                counts["source_reached_strong_reviewed"]+=1
                if q["review"]!="yes":
                    continue
                counts["source_reached_strong_yes"]+=1
                if q["original_endpoint"]!="same_legal":
                    continue
                counts["source_reached_strong_yes_same"]+=1
                base=points[uid,"stay"]
                qual=qualification(base,threshold)
                record=dict(fold=fold,scene=r["scene"],row_index=r["row_index"],row_sha256=uid,
                            category=r["category"],threshold=threshold,qualification=qual,source_points=base)
                registrations.append(record)
                for typ,n in qual.items():
                    counts[typ+"_all3"]+=int(n==3)
                    counts[typ+"_any"]+=int(n>0)
                    counts[typ+"_variable"]+=int(0<n<3)
                if not qual["range"]:
                    continue
                arms=[action_info(arm,r["branches"][arm],reviews.get((uid,arm)),points.get((uid,arm)),threshold)
                      for arm in ALL]
                certified={a["arm"]:a for a in arms if a["accepted"]}
                cheapest={}
                for name,g in GROUPS.items():
                    choices=[certified[a] for a in g if a in certified]
                    cheapest[name]=min(choices,key=lambda a:(a["actions"],a["distance_m"],a["arm"])) if choices else None
                subjects.append(dict(**record,arms=arms,cheapest=cheapest))
                for sub,enrolled in (("range",qual["range"]==3),("strict",qual["strict"]==3)):
                    if not enrolled:
                        continue
                    counts["enumerated_arms_"+sub]+=len(arms)
                    counts["achieved_arms_"+sub]+=sum(a["achieved"] for a in arms)
                    counts["actual_reviewed_"+sub]+=sum(a["review_query"] for a in arms)
                    for name,v in cheapest.items():
                        groups[sub][name]+=int(v is not None)
                        if v:
                            pool2cost[f"{sub}/{name}"].append(dict(row_sha256=uid,scene=r["scene"],row_index=r["row_index"],
                                arm=v["arm"],actions=v["actions"],turns=v["turns"],distance_m=v["distance_m"]))
            summary[key]=dict(counts=counts,opportunities=groups,minimum_cost=pool2cost)
    for name,records in (("strong_same_sources",registrations),("range_sources",subjects)):
        with (out/(name+".jsonl")).open("x",encoding="utf8") as f:
            for record in records:
                f.write(json.dumps(record,allow_nan=False)+"\n")
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/"completed.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir()},indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","geometry","out"):
        cli.add_argument(name,type=Path)
    a=cli.parse_args(); run(a.runs,a.geometry,a.out)
