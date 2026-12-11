"""Lock fresh development starts matched to every prior development stratum, using release metadata only."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

SEED="ch4-source180-dev12-prevision-v1"
PRIOR=("manifest.json","fresh_development_v1/manifest.json","expanded_fit_v1/manifest.json",
       "fit_near_far_v1/manifest.json","cohorts_v1/development.jsonl")


def digest(data):return hashlib.sha256(data).hexdigest()


def pose(scene, ep):
    q=ep["start_rotation"]
    length=math.sqrt(sum(x*x for x in q))
    q=tuple(round(x/length,7) for x in q)
    return scene,tuple(round(x,6) for x in ep["start_position"]), min(q,tuple(-x for x in q))


def run(split,out):
    import habitat_sim as hs
    fresh=json.loads((split/"fresh_development_v1/manifest.json").read_bytes())
    assets={a["scene"]:a for a in fresh["inventory"]}
    wanted=Counter((a["scene"],a["category"],a["distance_bin"]) for a in fresh["pilot"])
    if len(assets)!=12 or sum(wanted.values())!=60:
        raise ValueError("not the previously opened 12 development scenes")
    old=set();oldpose=set();oldsha=set();used={}
    for name in PRIOR:
        p=split/name;raw=p.read_bytes();used[name]=digest(raw)
        data=json.loads(raw)["pilot"] if p.suffix==".json" else [json.loads(line) for line in raw.splitlines() if line]
        for x in data:
            if x["scene"] in assets:
                old.add((x["scene"],x["row_index"]));oldsha.add(x["row_sha256"]);oldpose.add(pose(x["scene"],x))
    outhashes=set();newpose=set();allrows=[];rejected=Counter()
    for sc,a in sorted(assets.items()):
        if a["fold"]!="development" or a["split"]!="train" or not a["all_assets_present"]:
            raise ValueError("asset outside development")
        source=Path(a["source"])
        if digest(source.read_bytes())!=a["source_sha256"]:raise ValueError("changed source shard")
        mesh=Path(a["assets"]["navmesh"]["path"])
        if digest(mesh.read_bytes())!=a["assets"]["navmesh"]["sha256"]:raise ValueError("changed navmesh")
        pf=hs.PathFinder()
        if not pf.load_nav_mesh(str(mesh)):raise ValueError("invalid navmesh")
        with gzip.open(source,"rt") as f: ds=json.load(f)
        pools=defaultdict(list)
        for i,e in enumerate(ds["episodes"]):
            category=e["object_category"];g=e.get("info",{}).get("geodesic_distance")
            if not isinstance(g,(int,float)) or not math.isfinite(g) or g<=0:continue
            b=0 if g<5 else (1 if g<10 else 2)
            if (sc,category,b) not in wanted or (sc,i) in old:continue
            k=digest(json.dumps(e,sort_keys=True).encode());order=digest(f"{SEED}|{sc}|{category}|{b}|{k}".encode())
            pools[category,b].append((order,i,k))
        for (scene,cat,b),num in sorted(wanted.items()):
            if sc!=scene:continue
            if not a["goals"][cat]["oracle_eligible"]:raise ValueError("invalid registered scene/category")
            n=0
            for _,i,k in sorted(pools[cat,b]):
                e=ds["episodes"][i];pos=pose(sc,e)
                if k in (oldsha|outhashes) or pos in oldpose or pos in newpose:continue
                if not pf.is_navigable(e["start_position"]):
                    rejected["off_archived_navmesh"]+=1;continue
                row=dict(scene=sc,row_index=i,row_sha256=k,category=cat,raw_episode_id=str(e["episode_id"]),
                         source=str(source),source_sha256=a["source_sha256"],scene_path=e["scene_id"],
                         start_position=e["start_position"],start_rotation=e["start_rotation"],
                         initial_geodesic=e["info"]["geodesic_distance"],distance_bin=b,fold="development")
                allrows.append(row);outhashes.add(k);newpose.add(pos);n+=1
                if n==3*num:break
            if n!=3*num:raise ValueError(f"insufficient fresh starts {sc} {cat} {b}")
        del ds,pf
    allrows.sort(key=lambda r:(r["scene"],digest((SEED+r["row_sha256"]).encode())))
    out.mkdir(parents=True,exist_ok=False)
    plan=dict(seed=SEED,prior=used,rows=allrows,inventory=assets,excluded_prior_rows=len(old),excluded_prior_poses=len(oldpose),
              exclusion_uses_target=False,geometry_rejections=rejected,selection="3 fresh canonical row hashes per same scene/category/release-distance stratum count in dev60; original navmesh start navigability; independent of detections, new views and policy")
    p=out/"manifest.json";p.write_text(json.dumps(plan,sort_keys=True,indent=2,allow_nan=False))
    seal=dict(manifest_sha=digest(p.read_bytes()),n=len(allrows),scenes=len(assets),bins=Counter(r["distance_bin"] for r in allrows),
              categories=Counter(r["category"] for r in allrows),prior_duplicate_rows=len(oldsha&outhashes),prior_duplicate_poses=len(oldpose&newpose))
    (out/"seal.json").write_text(json.dumps(seal,indent=2));print(seal,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.split,a.out)
