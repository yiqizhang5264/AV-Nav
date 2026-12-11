"""Summarize point identity and eligibility per camera without counting seeds as independent views."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


PANELS = {"fit288":"f288", "dev60":"g60", "new407":"h407"}


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def label(value):
    return dict(point_identity=value["point_identity"],reason=value["reason"],
                offset_m=value.get("point_minus_sensor_m"),surface=value.get("surface_name"),
                apparent_surface_id=value.get("surface_id"),point_m=value.get("camera_z_m"),
                sensor_m=value.get("sensor_z_m"),nearby=value.get("homogeneous_pixels"))


def summarize(root, analysis, dst, replacements=None):
    dst.mkdir(exist_ok=False)
    report={}
    with (dst/"audited_cameras.jsonl").open("x",encoding="utf8") as output:
        for fold,tail in PANELS.items():
            base=root/"ch4_live_20261211_a"/("cloud_handoff_"+fold)
            table=base/"endpoints.jsonl"
            seal=json.loads((base/"completed.json").read_bytes())
            if digest(table.read_bytes())!=seal["output_sha"]:
                raise ValueError("native table seal "+fold)
            measurements=(replacements or {}).get(fold,analysis/fold)
            meta=json.loads((measurements/"protocol.json").read_bytes())
            if seal["output_sha"]!=meta["endpoint_sha256"]:
                raise ValueError("mismatched evaluator table "+fold)
            grouped=defaultdict(dict)
            for r in rows(measurements/"points.jsonl"):
                key=r["row_sha256"],r["arm"]
                rev=grouped[key].setdefault(r["branch"],{})
                if r["seed"] in rev:
                    raise ValueError("duplicate seed")
                rev[r["seed"]]=r
            counts=Counter()
            details=defaultdict(Counter)
            examples=defaultdict(list)
            sets=defaultdict(set)
            for record in rows(table):
                key,arm=record["row_sha256"],record["arm"]
                path=root/("ch4_source_views_20261211_"+tail)/f"{record['scene']}_{record['row_index']}"/(arm+".npz")
                with np.load(path) as arrays:
                    depth,mask=arrays["depth"],arrays["predicted_mask"]
                    if record["metric_sha"]!=digest(depth.tobytes()) or record["mask_sha"]!=digest(mask.tobytes()):
                        raise ValueError("depth/mask binding "+str(key))
                counts["views"]+=1
                sets["observed_prefixes"].add(key)
                result={k:record[k] for k in ("fold","row_sha256","row_index","scene","arm","category","original_endpoint","review")}
                for branch in ("native","without_near_gate"):
                    trials=grouped[key,arm][branch]
                    if set(trials)!={0,1,2}:
                        raise ValueError("missing seeded trial")
                    seeds=[trials[i] for i in range(3)]
                    goals=[trial[branch]["goal"] for trial in record["trials"]]
                    for z,goal in zip(seeds,goals):
                        if goal and z.get("nearest_pixel") is not None and goal.get("raw_depth_m") is not None:
                            if not math.isclose(goal["raw_depth_m"],z["sensor_z_m"],abs_tol=1e-5):
                                raise ValueError("recorded raw depth/pixel mismatch")
                    result[branch]=[label(v) for v in seeds]
                    tag=record["original_endpoint"]
                    event={
                        "returned": [bool(x) for x in goals],
                        "same": [x["point_identity"]=="same_legal" for x in seeds],
                        "other_legal": [x["point_identity"]=="other_legal" for x in seeds],
                        "legal_source_unresolved": [x["point_identity"]=="legal_source_unresolved" for x in seeds],
                        "same_named_nonlegal": [x["point_identity"]=="same_named_nonlegal" for x in seeds],
                        "known_nonlegal_other": [x["point_identity"]=="other_named_surface" for x in seeds],
                        "foreground": [x["reason"]=="point_in_front_of_visible_surface" for x in seeds],
                        "max5_foreground": [x["reason"]=="point_in_front_of_visible_surface" and
                                            math.isclose(x["camera_z_m"],5.,abs_tol=1e-4) for x in seeds],
                        "occluded": [x["reason"]=="point_behind_visible_surface" for x in seeds],
                        "independent_missing": [x["reason"]=="missing_independent_scene_confirmation" for x in seeds],
                        "boundary": [x["reason"]=="semantic_boundary" for x in seeds],
                        "surface_unknown": [x["point_identity"]=="unknown" for x in seeds],
                    }
                    for name,flags in event.items():
                        for certainty,qualifies in (("any",any(flags)),("all3",all(flags))):
                            if qualifies:
                                metric=f"{branch}/{name}/{certainty}"
                                counts[metric]+=1;details[metric][tag]+=1;sets[metric].add(key)
                                if certainty=="all3" and name in ("same","known_nonlegal_other","max5_foreground","same_named_nonlegal"):
                                    examples[metric].append(dict(scene=record["scene"],index=record["row_index"],arm=arm,
                                        endpoint=tag,ids=[x.get("surface_id") for x in seeds],names=[x.get("surface_name") for x in seeds]))
                native=result["native"];removed=result["without_near_gate"]
                if all(x["reason"]=="no_point" for x in native) and any(x["reason"]!="no_point" for x in removed):
                    name="new_return_without_gate"
                    counts[name]+=1;details[name][record["original_endpoint"]]+=1;sets[name].add(key)
                    identities={x["point_identity"] for x in removed}
                    for identity in identities:
                        counts[name+"/"+identity]+=1
                output.write(json.dumps(result,allow_nan=False)+"\n")
            report[fold]=dict(camera_counts=counts,by_original=details,unique_prefixes={k:len(v) for k,v in sets.items()},
                              all3_examples=examples,input_sha=seal["output_sha"])
    (dst/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path); p.add_argument("mesh_results",type=Path); p.add_argument("dst",type=Path)
    p.add_argument("--replacement", action="append", default=[], metavar="FOLD=DIR",
                   help="Explicit alternate result for a retained incomplete attempt")
    a=p.parse_args()
    replacements={name:Path(path) for name,path in (arg.split("=",1) for arg in a.replacement)}
    if set(replacements)-set(PANELS):
        raise ValueError("unknown replacement fold")
    summarize(a.root,a.mesh_results,a.dst,replacements)
