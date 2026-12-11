"""Summarize body-fixed visibility and single-step policies in the registered route comparison."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
from source_pair import save, digest


def present(frames, minimum, complete):
    hit = any(any(v >= minimum for v in f["gt"].values()) for f in frames)
    return True if hit else False if complete else None


def mask_role(d, complete):
    if not d["top"]:
        return "no_box"
    q = d["top"]
    if any(v["iou"] >= .5 for v in q["legal"]):
        return "strong_matched" if q["confidence"] >= .80 else "weak_matched"
    if complete and all(v["overlap"] == 0 for v in q["legal"]):
        return "zero"
    return "partial_or_unknown"


def read(row):
    result = {k:row[k] for k in ("uid", "role", "category", "partner", "stratum", "status",
                                  "source_mode", "t", "d", "source_pitch")}
    result["scene"] = row["uid"].split(":")[0]
    if row["status"] != "observed":
        return result
    yaw, ordinary = row["yaw"], row["ordinary"]
    choice = row["online_yaw"]
    complete = row["complete_inventory"]
    if len(yaw) != 12 or choice not in (0,1,11):
        raise ValueError("Missing yaw sequence")
    sets = {"source": yaw[:1], "yaw_sweep": yaw, "online_yaw": [yaw[choice]],
            "ordinary_11_including_source": [yaw[0], *ordinary], "opposite": [yaw[(-choice)%12]]}
    if not choice or ordinary:
        sets["ordinary_equal_cost"] = [ordinary[0] if choice else yaw[0]]
    result.update(complete=complete, ordinary_actions=len(ordinary), online_cost=int(bool(choice)),
                  max_source=max(yaw[0]["gt"].values(), default=0),
                  largest_yaw=max((max(f["gt"].values(),default=0) for f in yaw), default=0),
                  detectors={}, visibility={})
    for name, group in sets.items():
        result["visibility"][name] = {str(n): present(group,n,complete) for n in (1,3072)}
    keys={"source":"yaw0","online_yaw":"yaw"+str(choice),"opposite":"yaw"+str((-choice)%12),
          "ordinary_equal_cost":"ordinary1" if choice else "yaw0"}
    for name,k in keys.items():
        z=row["detectors"].get(k)
        result["detectors"][name]=mask_role(z,complete) if z is not None else "natural_early_terminal"
    return result


def summarize(rows):
    out = {}
    for group in ("failure","matched_success"):
        for level in ("all",0,1,2,3):
            subset=[r for r in rows if r["role"]==group and (level=="all" or r["stratum"]==level)]
            counts=defaultdict(Counter)
            for r in subset:
                counts["status"][r["status"]]+=1
                if "visibility" not in r:
                    continue
                counts["online_yaw_actions"][str(r["online_cost"])]+=1
                counts["ordinary_horizon"][str(r["ordinary_actions"])]+=1
                for arm,d in r["visibility"].items():
                    for threshold,value in d.items():
                        counts[arm+"/pixels>="+threshold][str(value)]+=1
                for arm,role in r["detectors"].items():
                    counts[arm+"/top_mask"][role]+=1
                for threshold in ("1","3072"):
                    for arm in ("yaw_sweep","ordinary_11_including_source","online_yaw"):
                        pair=[r["visibility"][k][threshold] for k in ("source",arm)]
                        counts[f"source_to_{arm}/{threshold}"][str(pair)]+=1
            out[group+"/"+str(level)] = dict(registered=len(subset), counts=counts)
    return out


def comparison(rows):
    table={r["uid"]:r for r in rows}
    out={}
    for arm in ("source","yaw_sweep","ordinary_11_including_source","online_yaw"):
        for threshold in ("1","3072"):
            groups=defaultdict(list)
            for r in rows:
                other=table.get(r.get("partner"))
                if r["role"]!="failure" or not other or r["status"]!="observed" or other["status"]!="observed":
                    continue
                a,b=(q["visibility"][arm][threshold] for q in (r,other))
                if a is not None and b is not None:
                    groups[r["scene"]].append(int(a)-int(b))
            if groups:
                mat=np.array([[sum(x),len(x)] for x in groups.values()])
                draws=np.random.default_rng(903).integers(len(mat),size=(5000,len(mat)))
                boot=mat[draws].sum(axis=1); v=mat.sum(axis=0)
                out[arm+"/"+threshold]=dict(matched_pairs=int(v[1]),scenes=len(mat),
                    failure_minus_success=float(v[0]/v[1]),cluster95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist())
    return out


def run(source,out):
    out.mkdir(parents=True,exist_ok=False)
    plan=json.loads((source/"design.json").read_text())
    save(out/"design.json",dict(plan=digest(source/"design.json"),code=digest(Path(__file__)),
         thresholds=[1,3072],scope="Any named legal instance visible, and at least 1% of image (3072 pixels) of a single legal instance; incomplete inventory absent counts unknown. Source, one nonprivileged centering action and its equal cost controls, up to 11 naturally available subsequent frames, all 12 headings. Turning budget <=11 actions; yaw endpoints do not move the body, so they alone cannot fix failed STOP distance. Event-conditioned measurements, no claims of navigation recovery. Unequal stratum sampling means the aggregate unweighted rows do not estimate the population rate of 583 failures. Matched success comparison uses only evaluable same-scene/category/version/distance pairs."))
    while not (source/"complete.json").exists():
        time.sleep(8)
    rows=[read(json.loads((source/f"{i:03d}_{q['uid'].replace(':','_')}.json").read_text()))
          for i,q in enumerate(plan["rows"])]
    save(out/"rows.json",rows)
    save(out/"summary.json",dict(registered=len(rows),groups=summarize(rows),matched=comparison(rows)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.source,a.out)
