"""Check frozen next-view scores against the labeled physical surface under each first cue."""
import argparse
from collections import Counter,defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import observed_surface_labels as surf
import source_views as v


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def one(sim,row,raw,owner):
    agent=sim.get_agent(0)
    v.set_start(agent,row)
    for _ in range(raw["prefix"][-1]["right_turns"]):agent.act(3)
    state=agent.get_state()
    anchor=surf.snapshot(sim,raw["branches"]["stay"])
    if surf.checksum(anchor["sem"])!=owner["semantic_image_hash"]:raise ValueError("Scene instance image has changed")
    instance=owner["all_mask_instances"][0]["id"]
    focal=320/np.tan(np.deg2rad(79/2))
    ref=surf.cloud(anchor,state.sensor_states["depth"],instance,focal)
    refs=[surf.cells(ref,e) for e in (.02,.05)]
    results={}
    for name,b in raw["branches"].items():
        agent.set_state(state,True)
        for cmd in b["commands"]:agent.act(cmd)
        obs=surf.snapshot(sim,b)
        pose=agent.get_state().sensor_states["depth"]
        pts=surf.cloud(obs,pose,instance,focal)
        vox=[surf.cells(pts,e) for e in (.02,.05)]
        results[name]=dict(achieved=b["achieved"],cost=len(b["commands"]),source_id_pixels=int(np.count_nonzero(obs["sem"]==instance)),
            seen_voxels=list(map(len,vox)),novel_voxels=[int(np.setdiff1d(w,r,assume_unique=True).size) for w,r in zip(vox,refs)],
            rgb=b["rgb_sha256"],depth=b["depth_sha256"])
    if any(results["stay"]["novel_voxels"]):raise ValueError("Reference claims surface novelty")
    return results


def statistics(rows,preds):
    results={}
    metrics=["naive_novelty","consistent_novelty","naive_novelty_per_cost","consistent_novelty_per_cost"]
    for scope,cohort in (("all_bound",rows),("legal",[r for r in rows if r["role"]=="legal_goal"]),
                         ("other_unambiguous_name",[r for r in rows if r["role"]=="other_informative_raw"])):
        units={}
        for cell,edge in ((0,"0.02m"),(1,"0.05m")):
            rank=defaultdict(list);utility=defaultdict(list);pairs=[];max_positive=0;avg_cost=defaultdict(list)
            for row in cohort:
                pred=preds[row["uid"]]
                br=row["views"];available=[k for k,v0 in br.items() if k!="stay" and v0["achieved"]]
                targets=[br[k]["novel_voxels"][cell] for k in available]
                maximum=max([0,*targets]);max_positive+=bool(maximum)
                rho={}
                for k in metrics:
                    expected=[pred["scores"][a][k] for a in available]
                    if len(set(targets))>1 and len(set(expected))>1:
                        rho[k]=float(spearmanr(expected,targets).statistic)
                        rank[k].append(rho[k])
                if "naive_novelty" in rho and "consistent_novelty" in rho:pairs.append([rho["naive_novelty"],rho["consistent_novelty"]])
                for p,choice in {**pred["choices"],"stationary":"stay","forward":"forward"}.items():
                    a=br[choice];gain=a["novel_voxels"][cell] if a["achieved"] else 0
                    if maximum:utility[p].append(gain/maximum)
                    avg_cost[p].append(a["cost"])
            units[edge]=dict(examples=len(cohort),nonzero_oracle=max_positive,paired_ranking_n=len(pairs),
               mean_rho_naive_vs_consistent=np.mean(pairs,axis=0).tolist() if pairs else None,
               rho_means={k:dict(n=len(vv),mean=float(np.mean(vv))) for k,vv in rank.items()},
               selected_fraction_of_positive_oracle={k:float(np.mean(vv)) for k,vv in utility.items()},
               average_commands={k:float(np.mean(vv)) for k,vv in avg_cost.items()})
        results[scope]=units
    return results


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    datasets=[];reg=[]
    for name,run,man in zip(("expanded_fit","fresh_development"),a.run,a.manifest):
        raw={r["row_sha256"]:r for r in lines(run/"outcomes.jsonl")}
        p=read(run/"surface_predictions_ad5379c.json"); predictions={r["uid"]:r for r in p["rows"]}
        src=read(man);protocol=read(run/"protocol.json");manifest_sha=v.sha(man.read_bytes())
        if p["manifest_sha256"]!=manifest_sha or protocol["manifest_sha256"]!=manifest_sha:raise ValueError("Different experiment manifest")
        owner={r["uid"]:r for r in lines(a.ownership/(name+".jsonl"))}
        source=read(a.ownership/"strict_class_resolution"/(name+".json"))
        classes={r["uid"]:r["majority"] for r in source["rows"]}
        wanted=[r for r in src["pilot"] if classes.get(r["row_sha256"]) in ("legal_goal","other_informative_raw")]
        if set(owner)!={uid for uid,r in raw.items() if r["acquired"]}:raise ValueError("Unregistered source mask coverage")
        for r in wanted:
            uid=r["row_sha256"];b=raw[uid]["branches"]["stay"]
            if predictions[uid]["source_rgb"]!=b["rgb_sha256"] or owner[uid]["verified_source_rgb"]!=b["rgb_sha256"]:raise ValueError("Score or ownership refers to another camera")
        reg.append(dict(name=name,all_starts=len(raw),triggers=len(owner),eligible=len(wanted),uids=[r["row_sha256"] for r in wanted],
            frozen_score_file=v.sha((run/"surface_predictions_ad5379c.json").read_bytes()),frozen_ownership=v.sha((a.ownership/(name+".jsonl")).read_bytes())))
        datasets.append((name,wanted,raw,owner,classes,predictions,{s["scene"]:s for s in src["inventory"]}))
    v.dump(a.out/"protocol.json",dict(cohorts=reg,criteria="Single labeled ID strictly covers >50% of the source SAM mask; source ID, raw name and simulator agree, exclude generic unknown/mixtures. Use that ID whatever the task category. Compare within-prefix predicted rank to real new world-space surface cells. Primary voxel edge 2cm, 5cm sensitivity. Independent held-out scenes reported separately."))
    while not a.after.exists():time.sleep(15)
    priority=a.renderer_lock.with_suffix(".priority")
    for name,rows,raw,owners,classes,preds,inv in datasets:
        items=[]
        with (a.out/(name+".jsonl")).open("x",buffering=1) as log:
            for scene in dict.fromkeys(r["scene"] for r in rows):
                current=[r for r in rows if r["scene"]==scene];index=0
                while index<len(current):
                    if priority.exists() or v.free_gpu_mib(a.gpu)<6144:
                        time.sleep(5);continue
                    with a.renderer_lock.open("a") as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        if priority.exists() or v.free_gpu_mib(a.gpu)<6144:continue
                        sim=v.build_sim(inv[scene],a.gpu)
                        try:
                            while index<len(current) and not priority.exists() and v.free_gpu_mib(a.gpu)>=2048:
                                row=current[index];uid=row["row_sha256"];own=owners[uid]
                                views=one(sim,row,raw[uid],own)
                                item=dict(scene=scene,uid=uid,category=row["category"],source_id=own["all_mask_instances"][0]["id"],
                                          raw_name=own["all_mask_instances"][0]["raw"],role=classes[uid],views=views)
                                log.write(json.dumps(item,allow_nan=False)+"\n");items.append(item);index+=1
                        finally:sim.close()
        v.dump(a.out/(name+"_stats.json"),statistics(items,preds))
    v.dump(a.out/"complete.json",dict(groups={r["name"]:r["eligible"] for r in reg}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,nargs=2,required=True);p.add_argument("--manifest",type=Path,nargs=2,required=True)
    for k in ("ownership","out","renderer-lock","after"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--gpu",type=int,default=2);a=p.parse_args()
    rt=read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),*filter(None,rt["paths"])]
    import numpy as np,habitat_sim as hs,quaternion
    from scipy.stats import spearmanr
    v.np,v.hs,surf.np,surf.quat=np,hs,np,quaternion
    main(a)
