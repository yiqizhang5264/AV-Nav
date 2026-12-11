"""Collect the prospective winners before binding their actuation and held-out images."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("scan", "classification", "control", "audit", "episode", "out"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    rank_file = args.scan/"geometry_ranks.json"
    paths = [rank_file, args.classification, args.control, args.audit, args.episode]
    ranks = read(rank_file)
    classification = read(args.classification)
    drives = {c["name"]: c for c in read(args.control)["result"]}
    spheres = {r["index"]: r for r in read(args.audit)["strict_sphere_checks"]}
    measured = {v["name"]: v for v in read(args.episode)["views"]}
    result = dict(hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  backend=ranks["backend"], elapsed_scan_and_coverage_seconds=ranks["elapsed"],
                  classifier=classification["weight_dataset"],
                  strict_sphere_passes=sum(k["passes_necessary_samefloor_pose_conditions"] for k in spheres.values()),
                  ground_controller_successes=sum(k["termination"]=="observation_pose_reached" for k in drives.values()),
                  decisions={})
    for label in ["classification_ce", "coverage"]:
        if label=="classification_ce":
            groups = classification["groups"]
            gtop = groups["ground"]["ranking"][:3]
            stop = groups["sphere"]["ranking"][:3]
            ground = gtop[0]["view"]
            sphere = stop[0]["view"]
        else:
            groups = ranks["groups"]
            gtop = [{k:v for k,v in row.items() if k!="samples"} for row in groups["ground"][:3]]
            stop = [{k:v for k,v in row.items() if k!="samples"} for row in groups["sphere"][:3]]
            ground = gtop[0]["name"]
            sphere = stop[0]["name"]
        case = dict(ground_top3=gtop, sphere_top3=stop, raw_sphere=spheres[int(sphere.split("_")[1])],
                    achieved_ground_pose=drives[ground], real_observation=measured[ground])
        assert case["achieved_ground_pose"]["episode_STOP_count"] == 0
        result["decisions"][label] = case
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__=="__main__":
    main()
