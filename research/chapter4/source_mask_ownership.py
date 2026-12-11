"""Offline ownership of every stored first-target mask across sealed source cohorts."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import source_views as v


def read(path):
    return json.loads(path.read_bytes())


def key(name):
    return " ".join(str(name).casefold().replace("_"," ").split())


def inventory(sim,table):
    by=defaultdict(list)
    for o in sim.semantic_scene.objects:
        if o is not None:
            by[int(o.semantic_id)].append((str(o.id),o.category.name() if o.category is not None else None))
    records={}
    for sid in set(by)|set(table):
        hits=by[sid]; raw=table.get(sid,{}).get("category")
        tags=[name for _,name in hits]
        exact=(sid>0 and len(hits)==1 and raw is not None and hits[0][1] is not None
               and key(raw)==key(hits[0][1]) and re.search(r"(?:^|_)"+str(sid)+"$",hits[0][0]) is not None)
        records[sid]=dict(raw=raw,runtime=tags,exact=exact)
    return records


def measure(sim,row,raw,run,objects,ds):
    agent=sim.get_agent(0)
    v.set_start(agent,row)
    for _ in range(raw["prefix"][-1]["right_turns"]):agent.act(3)
    obs=sim.get_sensor_observations(); b=raw["branches"]["stay"]; lab=obs["sem"].squeeze()
    counts={s:int(v.np.sum(lab==int(s))) for s in b["legal_pixels"]}
    check=counts==b["legal_pixels"] and v.sha(v.rgb_only(obs).tobytes())==b["rgb_sha256"] and v.sha(obs["depth"].tobytes())==b["depth_sha256"]
    if not check:raise ValueError("Source camera or ID count mismatch")
    scene,index,category=row["scene"],row["row_index"],row["category"]
    src=run/(scene+"_"+str(index))
    with v.np.load(src/"stay.npz",allow_pickle=False) as z:mask=z["predicted_mask"].astype(bool)
    old=read(src/"before_branches.json")
    if v.sha(mask.tobytes())!=old["source_mask_sha256"] or mask.shape!=lab.shape:
        raise ValueError("Actual source SAM mask does not match capture")
    target_ids={int(s) for s in counts}
    ep=ds["episodes"][index]
    if v.sha(json.dumps(ep,sort_keys=True).encode())!=row["row_sha256"]:raise ValueError("Wrong dataset row")
    goals=ds["goals_by_category"][Path(ep["scene_id"]).name+"_"+category]
    all_goal_ids={int(g["object_id"]) for g in goals}
    if target_ids!={int(g["object_id"]) for g in goals if g.get("view_points")}:raise ValueError("Wrong legal ID inventory")
    if not all(objects.get(s,{}).get("exact") for s in target_ids):raise ValueError("Legal IDs do not match runtime name and table")
    legal_names={key(objects[n]["raw"]) for n in target_ids}
    total=int(mask.sum()); vals,nums=v.np.unique(lab[mask],return_counts=True)
    records=[]
    for sid,n in sorted(zip(map(int,vals),map(int,nums)),key=lambda z:(-z[1],z[0])):
        obj=objects.get(sid,dict(raw=None,runtime=[],exact=False)); raw_name=key(obj["raw"])
        if not obj["exact"]:relation="background_or_unresolved"
        elif sid in target_ids:relation="legal_goal"
        elif raw_name==key(category):relation="literal_query_nonlegal"
        elif raw_name in legal_names:relation="same_raw_name_as_scene_legal_nonlegal"
        elif raw_name==key(v.ALIASES[category]):relation="deployed_detector_alias_nonlegal"
        else:relation="different_raw_label"
        records.append(dict(id=sid,pixels=n,mask_share=n/total,instance_pixels_in_image=int((lab==sid).sum()),
                            dataset_goal_even_without_viewpoint=sid in all_goal_ids,relation=relation,**obj))
    if sum(x["pixels"] for x in records)!=total:raise ValueError("Missing semantic pixels")
    if not records:status="empty_mask"
    elif records[0]["mask_share"]<=.5:status="no_single_instance_majority"
    else:status=records[0]["relation"]
    return dict(scene=scene,uid=row["row_sha256"],row_index=index,category=category,detector_label=v.ALIASES[category],
                latest_source_right_turn=raw["prefix"][-1]["right_turns"],confidence=b["detections"][0]["confidence"],
                verified_source_rgb=b["rgb_sha256"],verified_source_depth=b["depth_sha256"],verified_mask=old["source_mask_sha256"],
                semantic_image_hash=v.sha(lab.tobytes()),legal_pixels=counts,legal_raw_labels=sorted(legal_names),
                legal_set=sorted(target_ids),all_set_including_no_viewpoint=sorted(all_goal_ids),
                mask_pixels=total,strict_majority=status,all_mask_instances=records)


def summarize(records):
    scopes={}
    for label,rows in [("all",records),("no_legal_pixels",[r for r in records if not sum(r["legal_pixels"].values())])]:
        source_counts=Counter()
        raw=Counter()
        conditional=Counter()
        pixels=Counter()
        for row in rows:
            cat=row["category"]
            source_counts[row["strict_majority"]]+=1
            if row["all_mask_instances"]:
                top=row["all_mask_instances"][0]
                raw[(cat,str(top["raw"]),top["relation"])]+=1
            for q in row["all_mask_instances"]:
                pixels[q["relation"]]+=q["pixels"]
            conditional[(cat,row["strict_majority"])]+=1
        scopes[label]=dict(rows=len(rows),strict_majority=source_counts,
            raw_pairs=[dict(target=t,raw_dominant=r,relation=rel,count=n) for (t,r,rel),n in raw.most_common()],
            by_target=[dict(target=t,relation=r,n=n) for (t,r),n in sorted(conditional.items())],
            pooled_pixels_by_relation=pixels)
    return scopes


def main(a):
    a.out.mkdir(parents=True,exist_ok=False)
    registration=[]; datasets=[]
    for tag,run,manifest in zip(("expanded_fit","fresh_development"),a.run,a.manifest):
        meta=read(run/"protocol.json"); source=read(manifest)
        if v.sha(manifest.read_bytes())!=meta["manifest_sha256"] or source["pilot"]!=meta["samples"]:
            raise ValueError("Source registration mismatch")
        trials={q["row_sha256"]:q for q in map(json.loads,(run/"outcomes.jsonl").read_bytes().splitlines())}
        if len(trials)!=read(run/"complete.json")["n"] or set(trials)!={q["row_sha256"] for q in source["pilot"]}:raise ValueError("Incomplete or mixed cohort")
        selected=[row for row in source["pilot"] if trials[row["row_sha256"]]["acquired"]]
        registration.append(dict(tag=tag,all_rows=len(trials),uids=[r["row_sha256"] for r in selected],source=str(run),manifest=meta["manifest_sha256"],
                                 outcomes_sha=v.sha((run/"outcomes.jsonl").read_bytes())))
        datasets.append((tag,run,selected,trials,{g["scene"]:g for g in source["inventory"]}))
    v.dump(a.out/"registration.json",dict(cohorts=registration,
        rule="All and only source acquired, independent of semantic labels. First source top YOLO mask. Strict majority requires a single ID >50% with a verified scene-table and runtime name/ID. Other raw names are descriptive; no visual synonym is auto-promoted."))
    for tag,run,rows,trials,assets in datasets:
        records=[]
        with (a.out/(tag+".jsonl")).open("x",buffering=1) as stream:
            for scene in dict.fromkeys(r["scene"] for r in rows):
                batch=[r for r in rows if r["scene"]==scene];asset=assets[scene]
                label_path=Path(asset["assets"]["semantic_labels"]["path"])
                table=v.sem.semantic_table(label_path)
                with gzip.open(batch[0]["source"],"rt") as f:ds=json.load(f)
                v.wait_for_memory(a.gpu,6144)
                sim=v.build_sim(asset,a.gpu)
                try:
                    objs=inventory(sim,table)
                    for row in batch:
                        raw=trials[row["row_sha256"]]
                        result=measure(sim,row,raw,run,objs,ds)
                        stream.write(json.dumps(result,allow_nan=False)+"\n")
                        records.append(result)
                finally:
                    sim.close()
                del ds
        v.dump(a.out/(tag+"_summary.json"),summarize(records))
    v.dump(a.out/"complete.json",dict(triggers=[len(d[2]) for d in datasets],source_episodes=[r["all_rows"] for r in registration]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",nargs=2,required=True,type=Path);p.add_argument("--manifest",nargs=2,required=True,type=Path)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--gpu",type=int,default=2);a=p.parse_args()
    rt=read(v.RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json")
    sys.path[:]=[str(v.DEPLOY),str(v.RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,rt["paths"])]
    import numpy as np,habitat_sim as hs
    import probe_semantic_windows as sem
    v.hs,v.np,v.sem=hs,np,sem
    main(a)
