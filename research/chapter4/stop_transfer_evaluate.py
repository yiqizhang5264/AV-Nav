"""Freeze historical predictions, then bind native Habitat STOP to the exact camera positions."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score

from stop_transfer_sources import load,save,sha,subset


def wait(p):
    while not p.is_file():time.sleep(8)


def seal_predictions(a,predict):
    wait(a.sources/"complete.json")
    wait(a.live/"stop_pose_readout01/frozen.json")
    model=a.live/"stop_pose_readout01/frozen.json"
    rows=[];m=load(model)
    registration=load(a.sources/"registration.json")
    for scene in sorted({r["scene"] for r in registration["sources"]}):
        for r in load(a.sources/(scene+".json")):
            z={k:r[k] for k in ("uid","scene","cohort","file","sha","source_t","status")}
            z["views"]={}
            for name,v in r["views"].items():
                forecasts={};u=dict(binding=v["binding"],forecast=forecasts)
                if v["binding"]=="bound":
                    x=v["x"];u.update(x=x,level=v["level"],xyz=v["xyz"],rgb=v["rgb"],commands=v["commands"])
                    for k,model_data in m["models"].items():
                        forecasts[k]=predict(model_data,x) if x is None or v["level"] or k.split("/")[1]!="joint" else None
                z["views"][name]=u
            rows.append(z)
    if len(rows)!=130:raise ValueError("Denominator changed")
    save(a.out/"public_predictions.json",rows)
    save(a.out/"prediction_seal.json",dict(n=len(rows),trained_n=m["trained_n"],training_scenes=m["scene_count"],
        weights=sha(model.read_bytes()),source_registration=sha((a.sources/"registration.json").read_bytes()),
        code=sha(Path(__file__).read_bytes()),forecasts=sha((a.out/"public_predictions.json").read_bytes())))
    return rows


def collect_truth(a,rows):
    from source_pair import HIST,ROOT
    from oracle_stop_at_observation import measure
    sys.path[:0]=[str(ROOT/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,load(HIST)["paths"])]
    import habitat_sim,probe_action_geometry,probe_habitat_motion
    from replay_full_opportunities import check_start
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
    from habitat.tasks.nav.nav import StopAction,DistanceToGoal,Success,SPL
    from habitat.core.embodied_task import Measurements
    mods=(habitat_sim,probe_action_geometry,probe_habitat_motion,check_start,HabitatSim,StopAction,DistanceToGoal,Success,SPL,Measurements)
    meta,seq=subset(rows,ROOT)
    records=[]
    for r in rows:
        src=Path(r["file"])
        if sha(src.read_bytes())!=r["sha"]:raise ValueError("Camera record changed")
        camera=load(src);z=dict(uid=r["uid"],cohort=r["cohort"],scene=r["scene"],views={})
        records.append(z)
        if not r["views"]:continue
        if r["cohort"]=="natural":
            if r["views"]["stay"]["binding"]!="bound":
                z["reason"]="uncertain_source_pose";continue
            binding={name:dict(xyz=v["xyz"],attempted=v["commands"],achieved=True,ordinary_stopped=False)
                     for name,v in r["views"].items() if v["binding"]=="bound"}
            native=measure(meta[r["uid"]],seq[r["uid"]],dict(source_t=r["source_t"],branches=binding),{},mods)
            complete=camera["full_legal_inventory"]
        else:
            native=load(a.live/"oracle_stop_observation02"/src.name)
            if (native["uid"],native["group"],native["selection"])!=(r["uid"],r["cohort"],"test"):
                raise ValueError("Wrong matched-control native STOP")
            complete=camera["complete_legal_map"]
        z.update(native_terminal_matches=native["original_registration"],native_success_limit=native["success_limit"])
        if not native["original_registration"] or abs(native["success_limit"]-.10)>1e-8:
            z["reason"]="native_terminal_mismatch";continue
        for name,v in r["views"].items():
            if v["binding"]!="bound":continue
            stop=native["stops"].get("source_stop" if name=="stay" else name)
            if stop is None:continue
            if np.linalg.norm(np.asarray(v["xyz"])-stop["xyz"])>1e-5 or v["commands"]!=stop["actions"]:
                raise ValueError("Native STOP position or action binding differs")
            b=camera["branches"][name];d=b["detections"][0] if b["detections"] else None
            field,key=("gt","mask_iou") if r["cohort"]=="natural" else ("legal","iou")
            iou=max((q[key] for q in d[field]),default=0.) if d else 0.
            loc=int(stop["success"])
            if loc!=int(stop["distance_to_goal"]<native["success_limit"]):raise ValueError("Goal range mismatch")
            joint=int(loc and iou>=.5) if not loc or iou>=.5 or complete or d is None else None
            z["views"][name]=dict(location=loc,joint=joint,dist=stop["distance_to_goal"],iou=iou,complete=complete)
    save(a.out/"native_truth.json",records)
    return records


def performance(items,key,label,threshold):
    valid=[(y[label],x["forecast"].get(key)) for x,y in items if y[label] is not None]
    boxed=[(a,b) for a,b in valid if b is not None]
    true=sum(a==1 and b is not None and b>=threshold for a,b in valid)
    false=sum(a==0 and b is not None and b>=threshold for a,b in valid)
    missed=sum(a==1 and (b is None or b<threshold) for a,b in valid)
    yi=np.array([a for a,_ in boxed]);p=np.array([b for _,b in boxed])
    return dict(truth_n=len(valid),known_positives=sum(a for a,_ in valid),boxed_score=len(boxed),predicted_stops=true+false,
        correct=true,incorrect=false,missed=missed,brier=float(np.mean((yi-p)**2)) if len(p) else None,
        auc=float(roc_auc_score(yi,p)) if len(set(yi))>1 else None,
        ap=float(average_precision_score(yi,p)) if len(set(yi))>1 else None)


def main(a):
    sys.path.insert(0,str(a.methods))
    from score_stop_pose_calibration import predict,FEATURES
    a.out.mkdir(exist_ok=True,parents=True)
    if not (a.out/"prediction_seal.json").is_file():rows=seal_predictions(a,predict)
    else:
        seal=load(a.out/"prediction_seal.json")
        if sha((a.out/"public_predictions.json").read_bytes())!=seal["forecasts"] or sha(Path(__file__).read_bytes())!=seal["code"]:
            raise ValueError("Changed already-locked predictions")
        rows=load(a.out/"public_predictions.json")
    truth=collect_truth(a,rows) if not (a.out/"native_truth.json").exists() else load(a.out/"native_truth.json")
    result={}
    for cohort in ("natural","empty","nonempty"):
        rr=[(p,t) for p,t in zip(rows,truth) if p["cohort"]==cohort]
        keys=sorted({arm for p,t in rr for arm in p["views"]})
        group=dict(registered=len(rr),episodes_with_source=sum(bool(p["views"]) for p,t in rr),arms={})
        result[cohort]=group
        for name in [*keys,"all_views","distinct_photos"]:
            evidence=[];bnd=Counter()
            for p,t in rr:
                if (p["cohort"],p["uid"])!=(t["cohort"],t["uid"]):raise ValueError("Mismatched cohort or episode")
                seen=set()
                for arm,x in p["views"].items():
                    if name not in ("all_views","distinct_photos") and arm!=name:continue
                    if name=="distinct_photos" and x["binding"]=="bound":
                        token=(x["rgb"],tuple(x["xyz"]))
                        if token in seen:continue
                        seen.add(token)
                    bnd[x["binding"]]+=1
                    if x["binding"]!="bound":continue
                    if arm not in t["views"]:bnd["native_truth_unknown"]+=1;continue
                    evidence.append((x,t["views"][arm]))
                    if x["x"] is None:bnd["without_box"]+=1
                    if x["x"] is not None and not x["level"]:bnd["pitched_box_joint_unavailable"]+=1
            group["arms"][name]=dict(bindings=bnd,metrics={label+"/"+model:{str(t):performance(evidence,label+"/"+model,label,t)
                for t in (.8,.95)} for label in ("location","joint") for model in FEATURES})
    uids=defaultdict(set)
    for r in rows:uids[r["cohort"]].add(r["uid"])
    save(a.out/"summary.json",dict(results=result,overlap_natural_empty=sorted(uids["natural"]&uids["empty"]),
         overlap_natural_nonempty=sorted(uids["natural"]&uids["nonempty"]),
         public_seal=load(a.out/"prediction_seal.json"),truth_sha=sha((a.out/"native_truth.json").read_bytes())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("live","sources","methods","out"):p.add_argument(n,type=Path)
    main(p.parse_args())
