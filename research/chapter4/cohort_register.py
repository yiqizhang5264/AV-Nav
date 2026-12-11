"""Freeze separate Chapter 4 inputs without importing policy outputs into test selection."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from scipy.optimize import linear_sum_assignment

try:
    from .split_audit import digest_file, rank, row_hash
except ImportError:
    from split_audit import digest_file, rank, row_hash


def read_source(record):
    path = Path(record["source"])
    if digest_file(path) != record["source_sha256"]:
        raise ValueError("Source shard changed: " + str(path))
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)["episodes"]


def entry(role, record, i, ep):
    return dict(cohort=role, uid=f'hm3dv1/{record["split"]}/{record["scene"]}/{i}',
                scene=record["scene"], source=record["source"], source_sha256=record["source_sha256"],
                row_index=i, raw_episode_id=str(ep["episode_id"]), row_sha256=row_hash(ep),
                scene_path=ep["scene_id"], category=ep["object_category"],
                start_position=ep["start_position"], start_rotation=ep["start_rotation"],
                source_geodesic_m=ep["info"].get("geodesic_distance"))


def historic_queue(manifest, inventory):
    fp = Path(manifest["history_path"])
    if digest_file(fp) != manifest["history_sha256"]:
        raise ValueError("Historical provenance file changed")
    with fp.open(encoding="utf-8-sig", newline="") as f:
        history = {(r["scene_id"], r["dataset_row_sha256"]): r for r in csv.DictReader(f)}
    rows = []
    for record in sorted(inventory.values(), key=lambda r:r["scene"]):
        if record["split"] != "val":
            continue
        for i, ep in enumerate(read_source(record)):
            row = entry("historical_discovery",record,i,ep)
            old = history.pop((row["scene"],row["row_sha256"]))
            row["historical_uid"] = old["episode_uid"]
            row["historical_global_index"] = int(old["global_index"])
            row["historical_provenance"] = {k:old[k] for k in (
                "source_group","upstream_commit_recorded","adapter_commit_recorded",
                "suite_av_nav_commit_recorded","policy_sha256","policy_sha256_basis",
                "policy_sha256_inferred","policy_sha256_inference_basis","qwen_model")}
            rows.append(row)
    if history or len(rows) != manifest["total_episodes"]["val"]:
        raise ValueError("Historical episode matching was incomplete")
    return sorted(rows, key=lambda r:r["historical_global_index"])


def metadata_groups(episodes):
    groups = defaultdict(list)
    for i,e in enumerate(episodes):
        d = e.get("info",{}).get("geodesic_distance")
        if d is None or not math.isfinite(d) or d < 0:
            continue
        distance_bin = 0 if d < 5 else 1 if d < 10 else 2
        groups[(e["object_category"], distance_bin)].append(i)
    return groups


def assign_test_slots(group_counts, scene_quota, categories, seed):
    """Balanced assignment of scene, initial-distance and category slots."""
    scenes = sorted(group_counts)
    n = scene_quota * len(scenes)
    if n % len(categories) or scene_quota % 3:
        raise ValueError("The requested scene quota cannot balance categories/distances")
    slots = [(scene, j, j%3) for scene in scenes for j in range(scene_quota)]
    cat_slots = [(cat,j) for cat in categories for j in range(n//len(categories))]
    # Any cell can receive at most scene_quota assignments; do not exhaust rare bins.
    absent = 1 << 48
    options={}
    for scene,j,wanted in slots:
        for cat in categories:
            feasible=[b for b in range(3) if group_counts[scene].get((cat,b),0)>=scene_quota]
            if feasible:
                options[(scene,j,cat)]=min(feasible,key=lambda b:(abs(b-wanted),b))
    cost=[]
    for scene,j,wanted in slots:
        row=[]
        for cat,k in cat_slots:
            b=options.get((scene,j,cat))
            row.append(abs(b-wanted)*(1<<40) + int(rank(seed,"slot",scene,j,cat,k)[:8],16)
                       if b is not None else absent)
        cost.append(row)
    rows,cols = linear_sum_assignment(cost)
    if len(rows) != n or any(cost[r][c] == absent for r,c in zip(rows,cols)):
        raise ValueError("Cannot meet the fixed scene/category/distance quotas")
    grouped = defaultdict(list)
    for r,c in zip(rows,cols):
        scene,j,bucket = slots[r]
        cat=cat_slots[c][0]
        grouped[scene].append((j,cat,options[(scene,j,cat)]))
    return grouped


def heldout_queue(manifest, inventory, scene_quota, seed):
    scenes = manifest["folds"]["holdout"]
    counts = {}
    for scene in scenes:
        groups = metadata_groups(read_source(inventory[scene]))
        counts[scene] = {k:len(v) for k,v in groups.items()}
    categories = sorted(set(cat for groups in counts.values() for cat,_ in groups))
    slots = assign_test_slots(counts, scene_quota, categories, seed)
    out=[]
    for scene in scenes:
        record=inventory[scene]
        episodes=read_source(record)
        groups=metadata_groups(episodes)
        for j,cat,b in slots[scene]:
            options=groups[(cat,b)]
            loc=int(rank(seed,"row",scene,j,cat,b),16) % len(options)
            i=options[loc]
            options[loc]=options[-1]
            options.pop()
            row=entry("heldout",record,i,episodes[i])
            row["distance_bin"]=b
            row["annotation_id_audit_passed"]=record["goals"][cat]["oracle_eligible"]
            out.append(row)
    return out


def study_pose(row):
    return (row["scene"],row["category"],tuple(row["start_position"]),tuple(row["start_rotation"]))


def expand_fit(argv):
    parser=argparse.ArgumentParser(description="Register a disjoint balanced source-view queue.")
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--seed",default="ch4-expanded-fit-20261211-v1")
    args=parser.parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    d=json.loads(args.manifest.read_text())
    fit=d["folds"]["fit"]
    inv={r["scene"]:r for r in d["inventory"] if r["scene"] in fit and r["fold"]=="fit"}
    if set(inv)!=set(fit) or any(not r["all_assets_present"] for r in inv.values()):
        raise ValueError("Frozen fit scenes are incomplete")
    prior=[r for r in d["pilot"] if r["fold"]=="fit"]
    prior_index={(r["scene"],r["row_index"]) for r in prior}
    prior_hashes={r["row_sha256"] for r in prior}
    seen={study_pose(r) for r in prior}
    seen_hashes=set(prior_hashes)
    counts={}
    for scene,record in inv.items():
        groups=metadata_groups(read_source(record))
        counts[scene]={k:len(v) for k,v in groups.items() if record["goals"][k[0]]["oracle_eligible"]}
    cats=sorted({cat for g in counts.values() for cat,_ in g})
    slots=assign_test_slots(counts,6,cats,args.seed)
    selected=[]
    for scene in fit:
        record=inv[scene]
        eps=read_source(record)
        groups=metadata_groups(eps)
        for j,cat,b in slots[scene]:
            pool=groups[(cat,b)]
            attempts=0
            while pool:
                pos=int(rank(args.seed,"extra-row",scene,j,cat,b,attempts),16)%len(pool)
                i=pool[pos]
                pool[pos]=pool[-1]
                pool.pop()
                attempts+=1
                row=entry("fit",record,i,eps[i])
                pose=study_pose(row)
                if ((scene,i) not in prior_index and row["row_sha256"] not in seen_hashes
                        and pose not in seen):
                    seen.add(pose)
                    seen_hashes.add(row["row_sha256"])
                    row.update(fold="fit",distance_bin=b,initial_geodesic=row["source_geodesic_m"])
                    selected.append(row)
                    break
            else:
                raise ValueError("Expanded fit stratum exhausted: "+scene)
        for asset in record["assets"].values():
            asset_hash=digest_file(Path(asset["path"]))
            if asset.get("sha256",asset_hash)!=asset_hash:
                raise ValueError("Frozen pilot scene asset changed")
            asset["sha256"]=asset_hash
        del eps,groups
    if any(r["scene"] not in fit for r in selected):
        raise ValueError("Expanded fit includes another fold")
    flat=Counter(r["category"] for r in selected)
    if len(selected)!=6*len(fit) or len(set(flat.values()))!=1:
        raise ValueError("Expanded source allocation violates the balanced design")
    batches=[[] for _ in range(6)]
    for category in cats:
        rows=sorted((r for r in selected if r["category"]==category),
                    key=lambda r:rank(args.seed,"batch",r["row_sha256"]))
        for j,r in enumerate(rows):
            batches[j%6].append(r)
    parent=args.output_dir.parent
    base_hash=digest_file(args.manifest)
    with tempfile.TemporaryDirectory(prefix=".register-fit-",dir=parent) as tmp:
        st=Path(tmp)/"complete"
        st.mkdir()
        seals={}
        def dataset(name,rows):
            scene_set={r["scene"] for r in rows}
            data=dict(schema=d["schema"],seed=args.seed,origin_manifest_sha256=base_hash,
                      folds={"fit":[s for s in fit if s in scene_set]},pilot=rows,
                      inventory=[inv[s] for s in fit if s in scene_set],
                      eligibility="Assigned before policy execution. Include zero cue detections, blocked views and unreached probes; no baseline or candidate navigation outcomes used in selection.")
            path=st/name
            path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
            seals[name]=digest_file(path)
        dataset("manifest.json",selected)
        for j,rows in enumerate(batches,1):
            dataset(f"batch_{j:02d}.json",sorted(rows,key=lambda r:(fit.index(r["scene"]),r["row_index"])))
        with (st/"fit.jsonl").open("x",encoding="utf-8") as f:
            for row in selected:
                f.write(json.dumps(row,sort_keys=True)+"\n")
        seals["fit.jsonl"]=digest_file(st/"fit.jsonl")
        summary=dict(seed=args.seed,code_revision=subprocess.check_output(["git","rev-parse","HEAD"],
                     cwd=Path(__file__).parent,text=True).strip(),parent_manifest_sha256=base_hash,
                     file_sha256=seals,scenes=len(fit),episodes=len(selected),prior_fit=len(prior),
                     source_row_duplicates=0,source_pose_duplicates=0,other_fold_scene_overlap=sorted(
                         set(fit)&(set(d["folds"]["development"])|set(d["folds"]["holdout"])|set(d["val_vs_history"]))),
                     categories=flat,initial_distance_bins=Counter(row["distance_bin"] for row in selected),
                     geometry_status="No per-episode navmesh selection. Separate after-registration geometry audit.",
                     allocation="Six rows per physical fit scan; equal category counts; prefer two rows per distance bin within scan with nearest feasible bin fallback; each of six batches category-balanced.")
        (st/"seal.json").write_text(json.dumps(summary,sort_keys=True,indent=2)+"\n")
        os.rename(st,args.output_dir)


def fresh_development(argv):
    parser=argparse.ArgumentParser(description="One prespecified row per usable category in every unused development scan.")
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--seed",default="ch4-unseen-development-20261212-v1")
    args=parser.parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    data=json.loads(args.manifest.read_text())
    used={r["scene"] for r in data["pilot"] if r["fold"]=="development"}
    new=[s for s in data["folds"]["development"] if s not in used]
    if set(new)&(set(data["folds"]["fit"])|set(data["folds"]["holdout"])|set(data["val_vs_history"])):
        raise ValueError("New development leaked into another fold")
    inventory=[r for r in data["inventory"] if r["scene"] in new]
    categories=("bed","chair","plant","sofa","toilet","tv_monitor")
    selected,unavailable=[],[]
    for si,scene in enumerate(new):
        item=next(x for x in inventory if x["scene"]==scene)
        if item["split"]!="train" or item["fold"]!="development":
            raise ValueError("Unexpected source fold")
        eps=read_source(item)
        groups=metadata_groups(eps)
        for j,cat in enumerate(sorted(categories,key=lambda c:rank(args.seed,"category",c))):
            goal=item["goals"].get(cat)
            if not goal or not goal["oracle_eligible"] or not item["all_assets_present"]:
                reason="absent_scene_category" if not goal else "strict_goal_mapping" if not goal["oracle_eligible"] else "missing_asset"
                unavailable.append(dict(scene=scene,category=cat,reason=reason))
                continue
            wanted=(si+j)%3
            bins=[b for b in range(3) if groups.get((cat,b))]
            if not bins:
                unavailable.append(dict(scene=scene,category=cat,reason="no_finite_source_distance"))
                continue
            b=min(bins,key=lambda b:(abs(b-wanted),b))
            options=groups[(cat,b)]
            i=options[int(rank(args.seed,"row",scene,cat,b),16)%len(options)]
            row=entry("development",item,i,eps[i])
            row.update(fold="development",distance_bin=b,initial_geodesic=row["source_geodesic_m"])
            selected.append(row)
        for asset in item["assets"].values():
            asset["sha256"]=digest_file(Path(asset["path"]))
        del eps,groups
    if len({r["row_sha256"] for r in selected})!=len(selected) or len(selected)+len(unavailable)!=len(new)*len(categories):
        raise ValueError("Incomplete accounting by source category")
    digest=digest_file(args.manifest)
    manifest=dict(schema=data["schema"],seed=args.seed,origin_manifest_sha256=digest,
                  folds={"development":new},pilot=selected,inventory=inventory)
    parent=args.output_dir.parent
    with tempfile.TemporaryDirectory(prefix=".register-dev-",dir=parent) as tmp:
        st=Path(tmp)/"complete"
        st.mkdir()
        manifest_path=st/"manifest.json"
        manifest_path.write_text(json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False)+"\n")
        q=st/"development.jsonl"
        with q.open("x",encoding="utf-8") as f:
            for r in selected:
                f.write(json.dumps(r,sort_keys=True)+"\n")
        summary=dict(code_revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path(__file__).parent,text=True).strip(),
                     seed=args.seed,parent_sha256=digest, original_dev_scene_count=len(data["folds"]["development"]),
                     earlier_development_scenes=sorted(used),new_scans=new,table_slots=len(new)*len(categories),
                     unavailable=unavailable,episodes=len(selected),categories=Counter(r["category"] for r in selected),
                     initial_distance_bins=Counter(r["distance_bin"] for r in selected),
                     file_sha256={q.name:digest_file(q),manifest_path.name:digest_file(manifest_path)},
                     rule="One source row per eligible scene/category with rotating distance bin; no replacements for absent categories or failed annotation checks. No policy outcomes used.")
        (st/"seal.json").write_text(json.dumps(summary,sort_keys=True,indent=2)+"\n")
        os.rename(st,args.output_dir)


def pilot_queues(manifest, inventory):
    roles=defaultdict(list)
    grouped=defaultdict(list)
    for row in manifest["pilot"]:
        grouped[row["scene"]].append(row)
    for scene,items in grouped.items():
        record=inventory[scene]
        episodes=read_source(record)
        for item in items:
            i=item["row_index"]
            row=entry(item["fold"],record,i,episodes[i])
            if row["row_sha256"]!=item["row_sha256"]:
                raise ValueError("Pilot row changed")
            row["distance_bin"]=item["distance_bin"]
            roles[row["cohort"]].append(row)
    return roles


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True,help="New directory, immutable")
    p.add_argument("--per-scene",type=int,default=12)
    p.add_argument("--seed",default="ch4-final-cohort-20261211-v1")
    args=p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    d=json.loads(args.manifest.read_text())
    inv={r["scene"]:r for r in d["inventory"]}
    queues=pilot_queues(d, inv)
    queues["historical_discovery"]=historic_queue(d,inv)
    queues["heldout"]=heldout_queue(d,inv,args.per_scene,args.seed)
    groups={}
    for role,rows in queues.items():
        uids,hashes,scenes=[{r[k] for r in rows} for k in ("uid","row_sha256","scene")]
        if len(uids)!=len(rows) or len(hashes)!=len(rows):
            raise ValueError("Duplicate queue identity in "+role)
        if any(scenes & other for other in groups.values()):
            raise ValueError("Overlapping scenes between queues")
        groups[role]=scenes
    summary=dict(seed=args.seed,source_manifest_sha256=digest_file(args.manifest),
                 code_revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path(__file__).parent,
                                                       text=True).strip(),host=platform.node(), queues={},
                 physical_split="All physical scan IDs are disjoint across queues. Historical discovery is never designated a held-out test. Original policy success or failure was not used by the registrar.",
                 heldout_design="12 rows per frozen scene by default, equally many of each category overall. Target four per scene per start-distance bin; when infeasible, choose the closest feasible bin while preserving exact category and scene quotas. Registered before any evaluation outputs. Mesh and semantic compatibility are diagnostics; rows remain in the denominator.")
    for role,rows in queues.items():
        summary["queues"][role]=dict(episodes=len(rows),scenes=len(groups[role]),
            categories=Counter(r["category"] for r in rows),
            source_distance_bins=Counter(str(r.get("distance_bin","unstratified")) for r in rows))
    summary["historical_snapshot_groups"]=dict(Counter(
        r["historical_provenance"]["policy_sha256"] for r in queues["historical_discovery"]))
    parent=args.output_dir.parent
    if not parent.is_dir():
        raise FileNotFoundError(parent)
    with tempfile.TemporaryDirectory(prefix=".register-",dir=parent) as tmp:
        staging=Path(tmp)/"complete"
        staging.mkdir()
        for role,rows in queues.items():
            path=staging/(role+".jsonl")
            with path.open("x",encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
            summary["queues"][role]["file_sha256"]=digest_file(path)
        (staging/"register.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
        os.rename(staging,args.output_dir)


if __name__=="__main__":
    if sys.argv[1:2]==["expand-fit"]:
        expand_fit(sys.argv[2:])
    elif sys.argv[1:2]==["fresh-development"]:
        fresh_development(sys.argv[2:])
    else:
        main()
