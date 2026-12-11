"""Measure the native spatial handoff on every reached source and one-step weak or strong target mask."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from cloud_handoff import ALIASES, NATIVE_SHA, POLICY_SHA, native_methods, replay
from score_source_review import identity
from source_or_forward_review import FOLDS
from source_pair import PYTHON,digest,save


def one_panel(runs,archive,tag,out):
    src=runs/("ch4_source_views_20261211_"+FOLDS[tag])
    srcfile=src/"outcomes.jsonl"
    evidence=json.loads((archive/"protocol.json").read_text())
    if digest(srcfile)!=evidence["sha"][tag]:raise ValueError("Changed camera panel")
    out.mkdir(parents=True,exist_ok=True)
    pred=out/"protocol.json"
    design=dict(fold=tag,native=NATIVE_SHA,policy=POLICY_SHA,code=digest(Path(__file__)),
        source=digest(srcfile),verified=digest(archive/"completed.json"),
        selection="All enrolled sources and their achieved one-forward comparator. Store failures, no cues, empty masks and missing depth. Every nonempty mask is submitted to a fresh native cloud at three fixed seeds, including weak detections and negative Qwen judgments. Original Qwen answers and truth scored only after admission. Native near bypass is separate.",
        point_labels="Conditional on upper-level controller accepting this mask. Strict identity comes from separate calibrated depth and instance mesh, not source overlap. A range-limited point can retain direction.")
    if not pred.exists():save(pred,design)
    if json.loads(pred.read_text())!=design:raise ValueError("Changed physical admission experiment")
    if (out/"completed.json").exists():return
    mapper,update,ablation,offset,fov,filter_depth=native_methods()
    focal=320/np.tan(np.deg2rad(79/2))
    counts=Counter()
    parts=out/"records";parts.mkdir(exist_ok=True)
    for row in map(json.loads,srcfile.open()):
        uid=row["row_sha256"];path=parts/(uid+".json")
        if path.exists():continue
        entries=[]
        for arm in ("stay","forward"):
            entry=dict(fold=tag,arm=arm,**{key:row[key] for key in ("scene","row_index","row_sha256","category")},trials=[])
            if not row["acquired"]:
                entries.append(dict(entry,status="no_source"));continue
            branch=row["branches"][arm]
            q=json.loads((archive/"reviews"/f"{tag}_{uid}_{arm}.json").read_text())
            if q["rgb_sha256"]!=branch["rgb_sha256"] or q["seed"]!=173:raise ValueError("Different review source")
            if not branch["achieved"] or not branch["detections"] or q["status"]!="reviewed":
                entries.append(dict(entry,status=q["status"]));continue
            top=branch["detections"][0]
            folder=src/f'{row["scene"]}_{row["row_index"]}'
            with np.load(folder/(arm+".npz"),allow_pickle=False) as data:
                raw=data["depth"]
                mask=data["predicted_mask"].astype(np.uint8)
            if (hashlib.sha256(raw.tobytes()).hexdigest()!=branch["depth_sha256"] or
                    hashlib.sha256(mask.tobytes()).hexdigest()!=q["mask_sha256"]):
                raise ValueError("Depth or contour changed")
            norm=(raw.clip(.5,5.)-.5)/4.5
            processed=filter_depth(norm,blur_type=None)
            outer=bool(offset(None,mask))
            no_depth=np.array_equal(processed,np.ones_like(processed))
            name=ALIASES[row["category"]]
            trials=[]
            if not no_depth:
                for seed in (0,1,2):
                    args=(name,processed,mask,raw,focal,fov(focal,640),seed,outer)
                    native=replay(mapper,update,*args)
                    altered=replay(mapper,ablation,*args) if native["reason"]=="non_toilet_near" else native.copy()
                    trials.append(dict(seed=seed,native=native,without_near_gate=altered))
            role,matched=identity(top)
            entry.update(status="requires_monocular_depth" if no_depth else "measured",
                score=top["confidence"],review=q["parsed"] if q["parse_ok"] else "abstain",
                weak=top["confidence"]<.8,original_endpoint=role,legal_id=matched,top_gt=top["gt"],
                top_boxes=len(branch["detections"]),request_sha=q["request_sha256"],rgb_sha256=branch["rgb_sha256"],
                metric_sha=branch["depth_sha256"],mask_sha=q["mask_sha256"],outer_offset=outer,mask_pixels=int(mask.sum()),
                saturation=float((norm[mask!=0]>=1.).mean()),action_count=len(branch["commands"]),trials=trials)
            entries.append(entry)
        save(path,entries)
    final=out/"endpoints.jsonl"
    tmp=out/("endpoints_"+str(time.time_ns())+".partial")
    with tmp.open("x") as f:
        for row in map(json.loads,srcfile.open()):
            for entry in json.loads((parts/(row["row_sha256"]+".json")).read_text()):
                counts[entry["status"]]+=1
                if entry["status"]=="measured":f.write(json.dumps(entry,allow_nan=False)+"\n")
    if final.exists():
        if digest(final)!=digest(tmp):raise ValueError("Published camera endpoint table differs")
        tmp.unlink()
    else:tmp.rename(final)
    save(out/"completed.json",dict(counts=counts,output_sha=digest(final)))


def run(a):
    import fcntl
    a.out.mkdir(exist_ok=True,parents=True)
    lock=(a.out/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    mesh=Path(json.loads((a.runs/"ch4_native_point_mesh_20261212_a/new407_b.launch.json").read_text())["argv"][5])
    if mesh.name!="cloud_point_mesh.py":raise ValueError("Wrong independent physical attribution entry point")
    docs=dict(code=digest(Path(__file__)),mesh_sha=digest(mesh),library=str(mesh),
        panels=list(FOLDS),exclude="Natural motion with arbitrary sensor pitch uses a separate sensor replay.")
    if not (a.out/"design.json").exists():save(a.out/"design.json",docs)
    if json.loads((a.out/"design.json").read_text())!=docs:raise ValueError("Changed attribution helper")
    for tag in FOLDS:
        one_panel(a.runs,a.archive,tag,a.out/tag)
    for tag in FOLDS:
        receipt=a.out/(tag+"_mesh_receipt.json")
        if receipt.exists():continue
        completed=[p for p in a.out.glob(tag+"_mesh*") if p.is_dir() and (p/"completed.json").exists()]
        if len(completed)>1:raise ValueError("More than one completed physical attribution")
        if completed:out=completed[0]
        else:
            out=a.out/(tag+"_mesh")
            if out.exists():out=a.out/(tag+"_mesh_"+str(time.time_ns()))
            with (a.out/(out.name+".log")).open("x") as f:
                subprocess.run([PYTHON,"-u",str(mesh),str(a.runs),str(a.scenes),tag,str(a.out/tag/"endpoints.jsonl"),str(out)],
                               stdout=f,stderr=subprocess.STDOUT,check=True)
        save(receipt,dict(folder=str(out),points_sha=digest(out/"points.jsonl")))
    save(a.out/"complete.json",dict(folds=list(FOLDS)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("runs","archive","scenes","out"):p.add_argument(name,type=Path)
    run(p.parse_args())
