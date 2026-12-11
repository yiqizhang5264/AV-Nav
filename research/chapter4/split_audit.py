"""Audit the native HM3D ObjectNav split and select outcome-blind Chapter 4 pilots.

The source address of an episode is (shard, zero-based row, sorted JSON SHA256).
Raw episode IDs can repeat. No policy outputs or success labels drive selection.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def row_hash(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True).encode("utf-8")).hexdigest()


def rank(seed, *parts):
    return hashlib.sha256(json.dumps([seed, *parts]).encode("utf-8")).hexdigest()


def shards_at(root, split):
    base = root / split
    files = sorted((base / "content").glob("*.json.gz"))
    if not files or not (base / (split + ".json.gz")).is_file():
        raise ValueError("Missing official content or index under " + str(base))
    return {p.name[:-8]: p for p in files}


def historical_rows(index):
    scenes = defaultdict(dict)
    with index.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["dataset_row_sha256"]
            if key in scenes[row["scene_id"]]:
                raise ValueError("Duplicate historical row hash in " + row["scene_id"])
            scenes[row["scene_id"]][key] = row
    return scenes


def assets(root, rel):
    path = root / rel
    stem = path.name.split(".")[0]
    return {
        "visual": path,
        "navmesh": path.with_name(stem + ".basis.navmesh"),
        "semantic_mesh": path.with_name(stem + ".semantic.glb"),
        "semantic_labels": path.with_name(stem + ".semantic.txt"),
    }


def asset_record(path):
    return dict(path=str(path), resolved=str(path.resolve()),
                bytes=path.stat().st_size if path.is_file() else 0)


def read_labels(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {int(r[0]): r[2].strip().casefold() for r in csv.reader(f)
                if len(r) >= 3 and r[0].isdigit()}


def alias_agrees(goal, label):
    # Original ObjectNav object_name stores the raw HM3D semantic label and ID.
    raw = str(goal.get("object_name", ""))
    prefix, sep, integer = raw.rpartition("_")
    if sep and integer == str(goal["object_id"]):
        return label == prefix.casefold().strip()
    return False


def goal_checks(data, scene_file, labels):
    out = {}
    for key, goals in data["goals_by_category"].items():
        if not key.startswith(scene_file + "_"):
            raise ValueError("A goal dictionary key does not refer to its source scene")
        cat = key[len(scene_file) + 1:]
        ids = [int(g["object_id"]) for g in goals]
        if len(ids) != len(set(ids)) or any(g["object_category"] != cat for g in goals):
            raise ValueError("Duplicate instance ID or wrong category in " + key)
        all_views = [g.get("view_points") or [] for g in goals]
        missing_or_bad_views = sum(not views or not any(
            len(v.get("agent_state", {}).get("position", [])) == 3
            and all(math.isfinite(float(x)) for x in v["agent_state"]["position"])
            for v in views) for views in all_views)
        mismatches = [i for i,g in zip(ids,goals) if not alias_agrees(g, labels.get(i))]
        out[cat] = dict(instances=len(goals), viewpoints=sum(map(len, all_views)),
                        goals_lacking_valid_view=missing_or_bad_views,
                        mismatched_object_ids=mismatches,
                        oracle_eligible=bool(goals) and not missing_or_bad_views and not mismatches)
    return out


def history_match(scene, eps, history):
    expected = history.get(scene, {})
    matched, inconsistent = set(), []
    for idx, ep in enumerate(eps):
        h = row_hash(ep)
        old = expected.get(h)
        if old is None:
            inconsistent.append(idx)
            continue
        matched.add(h)
        if not (str(old["raw_episode_id"]) == str(ep["episode_id"])
                and old["target_category"] == ep["object_category"]
                and old["dataset_scene_path"] == ep["scene_id"]
                and json.loads(old["start_position_json"]) == ep["start_position"]
                and json.loads(old["start_rotation_json"]) == ep["start_rotation"]):
            inconsistent.append(idx)
    return dict(matched_hashes=len(matched), source_rows=len(eps),
                historical_rows=len(expected), missing_historical=len(expected.keys()-matched),
                inconsistent_row_count=len(inconsistent), first_inconsistent_rows=inconsistent[:5])


def choose_rows(eps, checks, seed, scene, position):
    # Four rows per scene, with category rotation and bounded geodesic strata.
    buckets = defaultdict(list)
    for idx, ep in enumerate(eps):
        cat = ep["object_category"]
        if not checks.get(cat, {}).get("oracle_eligible"):
            continue
        d = ep.get("info", {}).get("geodesic_distance")
        if d is None or not math.isfinite(d) or d < 0:
            continue
        bucket = 0 if d < 5 else 1 if d < 10 else 2
        buckets[(cat,bucket)].append(idx)
    cats = sorted({k[0] for k in buckets}, key=lambda c: rank(seed,"category",c))
    if not cats:
        return []
    rng = random.Random(int(rank(seed,"rows",scene), 16))
    selected = []
    for i in range(4):
        cat = cats[(position + i) % len(cats)]
        desired = (position + i) % 3
        for offset in range(3):
            bucket = (desired + offset) % 3
            options = buckets[(cat,bucket)]
            if options:
                loc = rng.randrange(len(options))
                idx = options[loc]
                options[loc] = options[-1]
                options.pop()
                selected.append((idx,bucket))
                break
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True, help="Habitat scene_datasets root")
    ap.add_argument("--history", type=Path, required=True)
    ap.add_argument("--seed", default="ch4-native-hm3d-split-20261211")
    ap.add_argument("--other-objectnav-root", type=Path, action="append", default=[])
    ap.add_argument("--output", type=Path, help="New output file, default stdout")
    args = ap.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    history = historical_rows(args.history)
    versions = {s:shards_at(args.episodes,s) for s in ("train","val")}
    train = set(versions["train"])
    discovery = set(history) | set(versions["val"])
    overlaps = sorted(train & discovery)
    ordered = sorted(train - discovery, key=lambda s: rank(args.seed,"fold",s))
    n = len(ordered)
    train_end, dev_end = 3*n//5, 4*n//5
    folds = dict(fit=ordered[:train_end], development=ordered[train_end:dev_end],
                 holdout=ordered[dev_end:])
    role = {s:k for k,scenes in folds.items() for s in scenes}
    pilots, inventory, val_check = [], [], {}
    seen_paths = {}
    category_issues = Counter()
    selected_scenes = Counter()
    for split, files in versions.items():
        for scene in sorted(files, key=lambda s: rank(args.seed,"fold",s)):
            path = files[scene]
            with gzip.open(path,"rt",encoding="utf-8") as f:
                data = json.load(f)
            eps = data["episodes"]
            if not eps:
                raise ValueError("Empty shard " + str(path))
            rel = eps[0]["scene_id"]
            if Path(rel).name.split(".")[0] != scene or any(ep["scene_id"] != rel for ep in eps):
                raise ValueError("Scene path and shard identity differ: " + str(path))
            paths = assets(args.assets,rel)
            location = seen_paths.setdefault(str(paths["visual"].resolve()), scene)
            if location != scene:
                raise ValueError("Two scene identifiers resolve to the same visual mesh")
            cfg_rel = eps[0].get("scene_dataset_config", "").split("scene_datasets/",1)[-1]
            config = args.assets / cfg_rel
            if not cfg_rel or not config.is_file():
                raise FileNotFoundError(config)
            info = {k:asset_record(v) for k,v in paths.items()}
            ok_assets = all(v["bytes"]>0 for v in info.values())
            go = goal_checks(data, Path(rel).name, read_labels(paths["semantic_labels"]))
            counts = Counter(ep["object_category"] for ep in eps)
            used = set(counts)
            if used - go.keys():
                raise ValueError("Episode target missing from category goals: " + str(path))
            category_issues.update({k:1 for k in used if not go[k]["oracle_eligible"]})
            ep_ids = Counter(str(ep["episode_id"]) for ep in eps)
            h = digest_file(path)
            record = dict(scene=scene, split=split, fold=role.get(scene,"discovery"),
                          source=str(path), source_sha256=h, episodes=len(eps),
                          scene_config=dict(path=str(config),sha256=digest_file(config)),
                          repeated_raw_id_excess=len(eps)-len(ep_ids), categories=counts,
                          assets=info, all_assets_present=ok_assets, goals=go)
            inventory.append(record)
            if split == "val":
                val_check[scene] = history_match(scene,eps,history)
            else:
                fold = role.get(scene)
                used_scenes = selected_scenes[fold]
                budget = {"fit":8,"development":4}.get(fold,0)
                if used_scenes < budget and ok_assets:
                    rows = choose_rows(eps,go,args.seed,scene,used_scenes)
                    if len(rows) == 4:
                        selected_scenes[fold] += 1
                        for k,asset in info.items():
                            asset["sha256"] = digest_file(paths[k])
                        for idx,bucket in rows:
                            ep=eps[idx]
                            pilots.append(dict(fold=fold,scene=scene,scene_path=rel,source=str(path),
                                               source_sha256=h,row_index=idx,raw_episode_id=str(ep["episode_id"]),
                                               row_sha256=row_hash(ep),category=ep["object_category"],
                                               start_position=ep["start_position"],start_rotation=ep["start_rotation"],
                                               initial_geodesic=ep["info"]["geodesic_distance"],distance_bin=bucket))
            del eps, data
    other = {}
    for other_root in args.other_objectnav_root:
        other[str(other_root)] = {}
        for split in ("train","val","test"):
            base = other_root/split/"content"
            if base.is_dir():
                names = {p.name[:-8] for p in base.glob("*.json.gz")}
                other[str(other_root)][split] = dict(scenes=len(names),
                    fit_overlap=sorted(names.intersection(folds["fit"])),
                    development_overlap=sorted(names.intersection(folds["development"])),
                    holdout_overlap=sorted(names.intersection(folds["holdout"])),
                    discovery_overlap=sorted(names.intersection(discovery)))
    manifest = dict(schema=1,seed=args.seed,python=sys.version.split()[0],hostname=platform.node(),
        history_sha256=digest_file(args.history),history_path=str(args.history),
        episodes_root=str(args.episodes.resolve()),scene_root=str(args.assets.resolve()),
        source_index_sha256={s:digest_file(args.episodes/s/(s+".json.gz")) for s in versions},
        method="Fixed SHA256 order by physical HM3D scan; first 60% fit, next 20% development, final 20% holdout. Official val and historical scenes excluded first. In outcome-blind hash order select 8 fit and 4 development eligible scans, 4 source rows apiece rotating category and 0-5/5-10/10+ m bins. No trigger or success precondition.",
        folds=folds,overlap_train_discovery=overlaps,history_only_scenes=sorted(history.keys()-versions["val"].keys()),
        other_release_scan_overlap=other,semantic_ineligible_scene_category_counts=category_issues,
        total_episodes={s:sum(x["episodes"] for x in inventory if x["split"]==s) for s in versions},
        val_vs_history=val_check,inventory=inventory,pilot=pilots)
    output=json.dumps(manifest,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf-8") as f:
            f.write(output)
    else:
        sys.stdout.write(output)


def verify_pilots(argv):
    """Read-only native navmesh checks and cross-release scan overlap."""
    import habitat_sim
    import numpy as np

    ap = argparse.ArgumentParser(description=verify_pilots.__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--queue", type=Path, help="Verify a frozen Chapter 4 cohort JSONL instead of pilot")
    ap.add_argument("--audit-new-val-assets", action="store_true",
                    help="Check official ObjectNav shards and semantic IDs of physical scans unique to the new val release")
    args = ap.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    d = json.loads(args.manifest.read_text())
    inventory = {s["scene"]: s for s in d["inventory"]}
    by_scene = defaultdict(list)
    queue = d["pilot"]
    if args.queue is not None:
        with args.queue.open(encoding="utf-8") as f:
            queue=[json.loads(line) for line in f if line.strip()]
        if len({r["uid"] for r in queue}) != len(queue):
            raise ValueError("Repeated queue UID")
        if len({r["cohort"] for r in queue}) != 1:
            raise ValueError("Cannot mix queue roles")
    for row in queue:
        by_scene[row["scene"]].append(row)
    rows = []
    for scan, subset in by_scene.items():
        scene = inventory[scan]
        pf = habitat_sim.PathFinder()
        if not pf.load_nav_mesh(scene["assets"]["navmesh"]["path"]):
            raise ValueError("Could not load navmesh for " + scan)
        source = Path(scene["source"])
        if digest_file(source) != scene["source_sha256"]:
            raise ValueError("Episode shard changed: " + str(source))
        with gzip.open(source, "rt", encoding="utf-8") as f:
            source_data = json.load(f)
        for row in subset:
            ep = source_data["episodes"][row["row_index"]]
            if row_hash(ep) != row["row_sha256"]:
                raise ValueError("Source episode no longer matches " + row["row_sha256"])
            start = np.array(ep["start_position"], dtype=np.float32)
            snapped = pf.snap_point(start)
            goals = source_data["goals_by_category"][Path(ep["scene_id"]).name + "_" + row["category"]]
            views = [v["agent_state"]["position"] for g in goals for v in g["view_points"]]
            query = habitat_sim.MultiGoalShortestPath()
            query.requested_start = start
            query.requested_ends = np.asarray(views,dtype=np.float32)
            reachable = bool(pf.find_path(query))
            dist = float(query.geodesic_distance) if reachable else None
            expected = row.get("initial_geodesic",row.get("source_geodesic_m"))
            diff = abs(expected - dist) if dist is not None else None
            snap_m = float(np.linalg.norm(snapped - start))
            rows.append(dict(scene=scan, fold=row.get("fold",row.get("cohort")), row_index=row["row_index"],
                             row_sha256=row["row_sha256"], category=row["category"],
                             source_geodesic_m=expected, measured_geodesic_m=dist,
                             abs_dist_difference_m=diff, reachable=reachable,
                             start_navigable=bool(pf.is_navigable(start)),
                             snap_displacement_m=snap_m if math.isfinite(snap_m) else None,
                             n_official_viewpoints=len(views)))
        del source_data
    folds = {name:set(scans) for name,scans in d["folds"].items()}
    folds["historical_discovery"] = set(d["val_vs_history"])
    prior = set.union(*folds.values())
    cross = {}
    for split in ("train","val","test"):
        content = args.release/split/"content"
        if not content.is_dir():
            continue
        names = {p.name[:-8] for p in content.glob("*.json.gz")}
        cross[split] = dict(release_scans=len(names),
            overlap_by_fold={k:sorted(names & v) for k,v in folds.items()},
            outside_all_v1=sorted(names-prior))
    comparisons={}
    if args.audit_new_val_assets:
        for scan in cross["val"]["outside_all_v1"]:
            path=args.release/"val"/"content"/(scan+".json.gz")
            with gzip.open(path,"rt",encoding="utf-8") as f:
                raw=json.load(f)
            eps=raw["episodes"]
            if not eps:
                raise ValueError("Empty val shard: "+str(path))
            rel=Path(eps[0]["scene_id"])
            if any(ep["scene_id"]!=str(rel) for ep in eps) or rel.name.split(".")[0]!=scan:
                raise ValueError("Wrong scan in "+str(path))
            # Alternate dataset prefix is explicit. Rebind it to the deployed HM3D
            # dataset only when the entire split/scene ordinal/mesh suffix agrees.
            root=Path(d["scene_root"])
            direct=(root/rel).is_file()
            if not direct and rel.parts[0]!="hm3d_v0.2":
                raise ValueError("Unknown raw scene prefix "+str(rel))
            suffix=rel if direct else Path("hm3d",*rel.parts[1:])
            paths=assets(root,suffix)
            data_assets={k:asset_record(p) for k,p in paths.items()}
            annotations=goal_checks(raw,rel.name,read_labels(paths["semantic_labels"]))
            required=set(e["object_category"] for e in eps)
            if required-annotations.keys():
                raise ValueError("New-release episode references absent goal category")
            mesh=habitat_sim.PathFinder()
            ok_navmesh=paths["navmesh"].is_file() and bool(mesh.load_nav_mesh(str(paths["navmesh"])))
            comparisons[scan]=dict(source=str(path),source_sha256=digest_file(path),episodes=len(eps),
                original_scene_path=str(rel),mapped_scene_path=str(suffix),direct_path_exists=direct,
                assets=data_assets,navmesh_loaded=ok_navmesh,category_goals=annotations,
                navigable_starts=sum(mesh.is_navigable(np.array(ep["start_position"],dtype=np.float32))
                                     for ep in eps) if ok_navmesh else None)
    out = dict(input_sha256=digest_file(args.manifest),
               queue_sha256=digest_file(args.queue) if args.queue else None,
               operation="Habitat PathFinder only, no renderer",
               habitat_sim_version=str(getattr(habitat_sim,"__version__",None)),
               native_requirement="Distances are computed to all official viewpoints for the target class. Frozen episode distance and deployed navmesh distance are reported separately. These differences are not navigation outcomes.",
               independent_release=str(args.release),release_scan_identity=cross,
               new_val_assets=comparisons,checks=rows)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(out,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    if sys.argv[1:2] == ["verify"]:
        verify_pilots(sys.argv[2:])
    else:
        main()
