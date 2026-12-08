"""Audit room metadata for the actual indexed HM3D ObjectNav validation episodes."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def sha256_file(path):
    hash_ = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hash_.update(block)
    return hash_.hexdigest()


def evidence_file(path):
    return {"path": str(path), "resolved_path": str(path.resolve(strict=True)),
            "sha256": sha256_file(path)}


def field_counts(records, field):
    counts = {"absent": 0, "null": 0, "populated": 0}
    for record in records:
        if field not in record:
            counts["absent"] += 1
        elif record[field] is None:
            counts["null"] += 1
        else:
            counts["populated"] += 1
    return counts


def read_regions(path):
    regions = defaultdict(Counter)
    object_ids = set()
    with path.open(encoding="utf-8", newline="") as stream:
        if stream.readline().strip() != "HM3D Semantic Annotations":
            raise ValueError(f"Unexpected annotation header in {path}")
        for object_id, _, category, region in csv.reader(stream):
            if int(object_id) in object_ids:
                raise ValueError(f"Repeated object {object_id} in {path}")
            object_ids.add(int(object_id))
            regions[int(region)][category.strip().lower()] += 1
    return regions


def region_counts(regions):
    return {
        "region_groups": len(regions),
        "toilet_groups": sum("toilet" in cats for cats in regions.values()),
        "bed_groups": sum("bed" in cats for cats in regions.values()),
        "bed_and_toilet_groups": sum("toilet" in cats and "bed" in cats for cats in regions.values()),
        "toilet_instances": sum(cats["toilet"] for cats in regions.values()),
        "bed_instances": sum(cats["bed"] for cats in regions.values()),
    }


def audit_scene(scene, rows, assets):
    dataset_files = {Path(row["dataset_file"]) for row in rows}
    meshes = {Path(row["dataset_scene_path"]) for row in rows}
    if len(dataset_files) != 1 or len(meshes) != 1:
        raise ValueError(f"Inconsistent scene assets for {scene}")
    dataset = dataset_files.pop()
    mesh = meshes.pop()
    if mesh.name != f"{scene}.basis.glb" or mesh.is_absolute() or ".." in mesh.parts:
        raise ValueError(f"Unexpected scene mesh {mesh} for {scene}")
    semantic = (assets / mesh).with_name(f"{scene}.semantic.txt")
    with gzip.open(dataset, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    episodes = data["episodes"]
    indices = [int(row["episode_id"]) for row in rows]
    if sorted(indices) != list(range(len(episodes))):
        raise ValueError(f"Master index coverage differs from dataset for {scene}")
    for index, row in zip(indices, rows):
        episode = episodes[index]
        serialized = json.dumps(episode, ensure_ascii=False, allow_nan=False, sort_keys=True)
        if (hashlib.sha256(serialized.encode("utf-8")).hexdigest() != row["dataset_row_sha256"]
                or episode["scene_id"] != row["dataset_scene_path"]
                or episode["object_category"] != row["target_category"]):
            raise ValueError(f"Dataset row differs for {scene}:{index}")
    goals = [goal for group in data["goals_by_category"].values() for goal in group]
    regions = read_regions(semantic)
    return {
        "scene": scene,
        "inputs": {"objectnav_content": evidence_file(dataset), "semantic_table": evidence_file(semantic)},
        "episodes": len(episodes), "goal_records": len(goals),
        "start_room": field_counts(episodes, "start_room"),
        "room_id": field_counts(goals, "room_id"), "room_name": field_counts(goals, "room_name"),
        "all_region_ids": region_counts(regions),
        "excluding_id_zero": region_counts({k: v for k, v in regions.items() if k != 0}),
        "shared_groups": [{"region_id": k, "raw_category_counts": dict(sorted(v.items()))}
                          for k, v in sorted(regions.items()) if "bed" in v and "toilet" in v],
    }


def audit(index, assets):
    by_scene = defaultdict(list)
    with index.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            by_scene[row["scene_id"]].append(row)
    if not by_scene:
        raise ValueError("Empty episode index")
    scenes = [audit_scene(key, rows, assets) for key, rows in sorted(by_scene.items())]
    totals = {"scenes": len(scenes), "episodes": sum(s["episodes"] for s in scenes),
              "goal_records": sum(s["goal_records"] for s in scenes)}
    for field in ("start_room", "room_id", "room_name", "all_region_ids", "excluding_id_zero"):
        totals[field] = {key: sum(s[field][key] for s in scenes) for key in scenes[0][field]}
    return {
        "definitions": {
            "episodes": "Archive ordinal within each scene; all index row SHA256 digests verified against canonical sorted-key episode JSON.",
            "goal_records": "All goal entries summed across each scene's goals_by_category buckets once, without multiplying by number of episodes.",
            "start_room": "Presence of episode.start_room, counting absent keys, explicit JSON null values and other values separately.",
            "room_id": "Presence of goal.room_id across goal_records.",
            "room_name": "Presence of goal.room_name across goal_records.",
            "region_groups": "Unique (scene, last-column integer in HM3D semantic.txt); each file row represents an annotated object instance.",
            "toilet_groups": "Region groups containing at least one exact raw class 'toilet' after stripping and lowercasing.",
            "bed_groups": "Same definition for raw class 'bed'.",
            "bed_and_toilet_groups": "Groups containing both raw classes, without using ObjectNav object IDs.",
            "toilet_instances": "Semantic table rows labelled exactly 'toilet'; bed_instances uses 'bed'.",
            "excluding_id_zero": "Sensitivity check omitting region ID zero separately within each scene.",
            "scope": "Group membership is not a room type, a portal, adjacency, or a route. Raw instances are not joined to ObjectNav goal IDs.",
        },
        "master_index": evidence_file(index), "scene_assets_root": str(assets),
        "resolved_scene_assets_root": str(assets.resolve(strict=True)),
        "totals": totals, "per_scene": scenes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--scene-assets", required=True, type=Path,
                        help="Directory containing the hm3d/val scene paths from the dataset.")
    parser.add_argument("--out", required=True, type=Path, help="New JSON filename; created exclusively.")
    args = parser.parse_args()
    result = audit(args.index, args.scene_assets)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["totals"], sort_keys=True))
