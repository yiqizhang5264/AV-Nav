"""Compare archived HM3D per-instance goal names with the local scene semantic table at the same label ID."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import re

from audit_module_events import csv_rows, dump_line, keyed
from build_episode_index import checksum,jdump
from probe_action_geometry import DEFAULT_SCENE_PREFIX, load_dataset, settings
from probe_semantic_windows import name_key,semantic_table


@lru_cache(maxsize=None)
def read_table(path):
    return semantic_table(path),checksum(path)


def instance_check(goal,category,table):
    sid=int(goal["object_id"])
    match=re.fullmatch(r"(.*)_(\d+)",str(goal.get("object_name","")))
    name=match[1] if match else None
    raw=(table.get(sid) or {}).get("category")
    if not match or int(match[2])!=sid or sid<=0 or goal.get("object_category") not in (None,category):
        status="inconsistent_dataset_goal"
    elif raw is None:
        status="id_absent_in_scene_table"
    elif name_key(name)==name_key(raw):
        status="same_normalized_instance_category"
    elif any({name_key(name),name_key(raw)} <= pool for pool in
             ({"sofa","couch"},{"tv","television","tv monitor","television set"})):
        status="possible_common_alias"
    else:
        status="different_instance_category"
    nearby=[offset for offset in (-3,-2,-1,1,2,3) if (sid+offset) in table and
            name_key(table[sid+offset]["category"])==name_key(name)]
    return dict(semantic_id=sid,dataset_object_name=goal.get("object_name"),dataset_instance_class=name,
                table_class=raw,check=status,viewpoints=len(goal.get("view_points",[])),
                nearby_id_offsets_with_same_name=nearby)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("index","geometry","renders","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    index=keyed(csv_rows(a.index))
    with a.geometry.open(encoding="utf-8") as f:
        geometries=keyed([json.loads(line) for line in f])
    with a.renders.open(encoding="utf-8") as f:
        renders=keyed([json.loads(line) for line in f])
    if index.keys()!=geometries.keys() or not renders.keys()<=index.keys():
        raise ValueError("Changed cohort or rendered identities")
    groups,assets={},defaultdict(list)
    for row in sorted(index.values(),key=lambda r:r["dataset_file"]):
        uid=row["episode_uid"]
        data,d_hash=load_dataset(Path(row["dataset_file"]))
        ep=data["episodes"][int(row["episode_id"])]
        geom=geometries[uid]
        scene,category=ep["scene_id"],ep["object_category"]
        key=Path(scene).name+"_"+category
        if (hashlib.sha256(jdump(ep).encode()).hexdigest()!=row["dataset_row_sha256"]
                or row["dataset_row_sha256"]!=geom["episode_row_sha256"] or geom["status"]!="aligned"
                or row["dataset_scene_path"]!=scene or row["target_category"]!=category
                or geom["goals_key"]!=key or geom["dataset_sha256"]!=d_hash):
            raise ValueError(f"Dataset identity mismatch at {uid}")
        rel=scene[len(DEFAULT_SCENE_PREFIX):] if scene.startswith(DEFAULT_SCENE_PREFIX) else scene
        root=Path(row["source_root"])/settings(Path(row["provenance_path"]).with_name("stderr.log"))["scenes_dir"]
        path=root/rel
        if not path.name.endswith(".basis.glb"):
            raise ValueError(f"Unexpected mesh path {path}")
        path=path.with_name(path.name[:-len(".basis.glb")]+".semantic.txt")
        table,t_hash=read_table(path)
        binding=(key,d_hash,t_hash)
        if binding not in groups:
            goals=[instance_check(g,category,table) for g in data["goals_by_category"][key]]
            if not goals or len({g["semantic_id"] for g in goals})!=len(goals):
                raise ValueError(f"Missing or repeated goals at {key}")
            groups[binding]=dict(scene=row["scene_id"],category=category,goals_key=key,dataset_file=row["dataset_file"],
                           dataset_sha256=d_hash,table_sha256=t_hash,table_paths=[],goals=goals,
                           runtime_uids=[],outcomes=Counter(),uids=[])
        group=groups[binding]
        if str(path) not in group["table_paths"]:
            group["table_paths"].append(str(path))
        group["uids"].append(uid)
        group["outcomes"][row["success"]]+=1
        if uid in renders and "error" not in renders[uid]:
            r=renders[uid]
            if (r["goals_key"]!=key or r["dataset_sha256"]!=d_hash or r["semantic_table_sha256"]!=t_hash
                    or r["episode_row_sha256"]!=geom["episode_row_sha256"]):
                raise ValueError(f"Different render binding at {uid}")
            render_goals={g["semantic_id"]:g for g in r["instance_mapping"]["goals"]}
            group_ids={g["semantic_id"] for g in group["goals"]}
            if set(render_goals)!=group_ids:
                raise ValueError(f"Render goal identity disagreement at {uid}")
            for g in group["goals"]:
                rg=render_goals[g["semantic_id"]]
                if (rg["dataset_object_name"]!=g["dataset_object_name"] or rg["raw_category"]!=g["table_class"]
                        or rg["viewpoints"]!=g["viewpoints"]):
                    raise ValueError(f"Render goal metadata disagreement at {uid}")
                runtime=dict(runtime_object_id=rg["runtime_object_id"],runtime_category=rg["runtime_category"],
                             rendered_identity_reasons=rg["reasons"])
                if "runtime" in g and g["runtime"]!=runtime:
                    raise ValueError(f"Render runtime identity differs across episodes {key}")
                g["runtime"]=runtime
            group["runtime_uids"].append(uid)
        assets[key].append(t_hash)
    tally=Counter()
    for g in groups.values():
        checks=Counter(i["check"] for i in g["goals"])
        n=len(g["uids"])
        g["checks"]=checks
        g["signed_offset_name_matches"]={offset:sum((i["check"]=="same_normalized_instance_category" if
                       offset==0 else offset in i["nearby_id_offsets_with_same_name"]) for i in g["goals"])
                        for offset in range(-3,4)}
        g["strict_all_same"]=checks["same_normalized_instance_category"]==len(g["goals"])
        tally.update(episodes=n,keys=1,goal_instances=len(g["goals"]),checked_by_render_keys=bool(g["runtime_uids"]),
                     strict_same_keys=g["strict_all_same"],strict_same_episodes=n*g["strict_all_same"])
    if len({uid for g in groups.values() for uid in g["uids"]})!=len(index):
        raise ValueError("Coverage changed")
    report=dict(counts=tally,distinct_goals_keys=len(assets),table_variants={k:sorted(set(v)) for k,v in assets.items()
                    if len(set(v))>1},inputs={str(p):checksum(p) for p in (a.index,a.geometry,a.renders,Path(__file__))})
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/"keys.jsonl").open("x",encoding="utf-8") as f:
        for k in sorted(groups):
            dump_line(f,groups[k])
    (a.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(tally))


if __name__=="__main__":
    main()
