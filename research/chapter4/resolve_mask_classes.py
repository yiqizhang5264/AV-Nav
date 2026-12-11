"""Report release-grounded mask categories while retaining explicit unknown labels and ambiguous mixtures."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_bytes())


def norm(s):
    return " ".join((s or "").casefold().replace("_"," ").split())


UNKNOWN={"unknown","unlabeled","unlabelled","unannotated","misc","miscellaneous","other","object","unidentified","unlabeled object","unknown object","other objects","unclassified","objects"}


def crosswalk(manifests):
    scenes={}
    for manifest in manifests:
        m=read(manifest)
        assets={s["scene"]:s for s in m["inventory"]}
        for row in m["pilot"]:scenes[row["scene"]]=(Path(row["source"]),assets[row["scene"]])
    out=defaultdict(lambda:defaultdict(list))
    for scene,(shard,inv) in scenes.items():
        with Path(inv["assets"]["semantic_labels"]["path"]).open(encoding="utf-8-sig") as f:
            next(f);ct={int(r[0]):r[2] for r in csv.reader(f,skipinitialspace=True) if r}
        with gzip.open(shard,"rt") as f:ds=json.load(f)
        for gkey,goals in ds["goals_by_category"].items():
            target=gkey.split(".glb_")[-1]
            if target not in ds["category_to_task_category_id"]:raise ValueError(f"Unknown category in {gkey}")
            for goal in goals:
                n=int(goal["object_id"]); source=ct.get(n); parts=re.fullmatch(r"(.*)_(\d+)",str(goal.get("object_name","")))
                if not source or not parts or n!=int(parts[2]) or norm(source)!=norm(parts[1]) or not goal.get("view_points"):continue
                out[target][norm(source)].append([scene,n])
    return dict(out)


def resolve(row,cw,criterion):
    top=row["all_mask_instances"][0] if row["all_mask_instances"] else None
    if top is None:return "empty"
    raw=norm(top["raw"])
    if criterion=="majority":
        if top["mask_share"]<=.5:return "mixed"
    elif top["pixels"] / (row["mask_pixels"]+top["instance_pixels_in_image"]-top["pixels"])<.5:
        return "iou_below_half"
    if not top["exact"] or raw in UNKNOWN or not raw:return "unannotated_or_generic"
    if top["relation"] in ("legal_goal","literal_query_nonlegal","same_raw_name_as_scene_legal_nonlegal","deployed_detector_alias_nonlegal"):return top["relation"]
    return "other_informative_raw"


def analyze(rows,cw):
    examples=[]
    for row in rows:
        top=row["all_mask_instances"][0] if row["all_mask_instances"] else None
        raw=norm(top["raw"]) if top else ""
        cat=row["category"]
        ids=cw.get(cat,{}).get(raw,[])
        examples.append(dict(uid=row["uid"],target=cat,raw=raw,scene=row["scene"],source_row=row["row_index"],score=row["confidence"],
            no_legal_pixels=sum(row["legal_pixels"].values())==0,majority=resolve(row,cw,"majority"),iou=resolve(row,cw,"iou"),
            shares=top["mask_share"] if top else None,raw_name_authorized_elsewhere=[s for s in ids if s[0]!=row["scene"]][:3],
            masked_legal_fraction=sum(q["mask_share"] for q in row["all_mask_instances"] if q["relation"]=="legal_goal")))
    result={}
    for name,subset in (("all",examples),("zero_legal_pixels",[r for r in examples if r["no_legal_pixels"]])):
        majority=Counter(x["majority"] for x in subset);iou=Counter(x["iou"] for x in subset)
        pairs=Counter((x["target"],x["raw"],x["majority"],bool(x["raw_name_authorized_elsewhere"])) for x in subset)
        result[name]=dict(n=len(subset),strict_majority=majority,strict_top_instance_iou_05=iou,
            informative_other_also_used_as_this_target_in_other_scene=sum(x["majority"]=="other_informative_raw" and bool(x["raw_name_authorized_elsewhere"]) for x in subset),
            raw_pairs=[dict(target=t,raw=z,majority=k,same_raw_used_as_legal_elsewhere=v,n=n) for (t,z,k,v),n in pairs.most_common()])
    return dict(aggregates=result,rows=examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("ownership",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--manifest",nargs=2,type=Path,required=True);a=p.parse_args()
    reg=read(a.ownership/"registration.json");a.output.mkdir(parents=True,exist_ok=False)
    for entry,path in zip(reg["cohorts"],a.manifest):
        if entry["manifest"]!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError("Unmatched source shard registration")
    cw=crosswalk(a.manifest)
    with (a.output/"release_crosswalk.json").open("x") as f:json.dump(cw,f,indent=1)
    if not (a.ownership/"complete.json").is_file():raise ValueError("Unfinished assignment")
    for c in reg["cohorts"]:
        rows=[json.loads(l) for l in (a.ownership/(c["tag"]+".jsonl")).read_bytes().splitlines()]
        if set(c["uids"])!={r["uid"] for r in rows} or len(rows)!=len(c["uids"]):raise ValueError("Coverage mismatch")
        results=analyze(rows,cw)
        with (a.output/(c["tag"]+".json")).open("x") as f:json.dump(results,f,indent=2,allow_nan=False)
