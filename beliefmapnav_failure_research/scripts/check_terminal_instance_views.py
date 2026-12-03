"""Measure each annotated instance against previously replayed terminal poses, without Habitat."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from build_episode_index import checksum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("geometry", "index", "output_json"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    result = json.loads(a.geometry.read_text(encoding="utf-8"))
    if checksum(a.index) != result["sha256"].get(str(a.index)):
        # The index can be given as a relative or absolute path.
        hashes = [h for name, h in result["sha256"].items() if Path(name).name == a.index.name]
        if hashes != [checksum(a.index)]:
            raise ValueError("Master index differs from the terminal sample input")
    with a.index.open(encoding="utf-8-sig", newline="") as src:
        master = {r["episode_uid"]: r for r in csv.DictReader(src)}
    output = []
    cached_path = cached_data = None
    for case in sorted(result["episodes"], key=lambda r: master[r["episode_uid"]]["dataset_file"]):
        row = master[case["episode_uid"]]
        path = Path(row["dataset_file"])
        if path != cached_path:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                cached_data = json.load(f)
            cached_path = path
        key = f"{Path(row['dataset_scene_path']).name}_{row['target_category']}"
        base_y = case["body_xyz"][1]
        items = []
        for goal in cached_data["goals_by_category"][key]:
            views = [v["agent_state"]["position"] for v in goal["view_points"]]
            if not views:
                continue
            dy = [v[1]-base_y for v in views]
            distances = [math.dist([v[0], v[2]], case["implied_policy_aim_xz"]) for v in views]
            items.append(dict(object_id=goal.get("object_id"), viewpoints=len(views),
                              signed_view_height_from_body_min_m=min(dy), signed_view_height_from_body_max_m=max(dy),
                              min_absolute_height_difference_m=min(map(abs,dy)),
                              min_view_xz_distance_from_policy_aim_m=min(distances)))
        if len(items) != case["instances_with_legal_viewpoints"]:
            raise ValueError(f"Changed viewpoint instance set for {case['episode_uid']}")
        output.append(dict(episode_uid=case["episode_uid"], dataset_goal_key=key, instances=items))
    with a.output_json.open("x", encoding="utf-8") as f:
        json.dump(dict(source_sha256=checksum(a.geometry), episodes=output), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
