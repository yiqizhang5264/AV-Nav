"""Count original outcomes and observed parking opportunities for a scene and two targets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def index(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_uid = {row["episode_uid"]: row for row in rows}
    if len(rows) != len(by_uid):
        raise ValueError(f"Duplicate episode UID in {path}")
    return by_uid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    master_path = args.root / "data/episode_master_index.csv"
    parking_path = args.root / "diagnostics/full_opportunity_summary_01/episodes.csv"
    master, parking = index(master_path), index(parking_path)
    if master.keys() != parking.keys():
        raise ValueError("UID coverage differs between historical results and parking ledger")
    scene = "p53SfW6mjZe"
    scene_rows = [row for row in master.values() if row["scene_id"] == scene]
    result = {
        "all_unique": len(master),
        "all_successful": sum(int(row["success"]) for row in master.values()),
        "scene": scene,
        "scene_episodes": len(scene_rows),
        "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (master_path, parking_path)},
        "groups": {},
    }
    for target in ("toilet", "bed"):
        records = []
        for row in sorted(scene_rows, key=lambda x: int(x["episode_id"])):
            if row["target_category"] != target:
                continue
            record = parking[row["episode_uid"]]
            assert record["status"] == "aligned" and record["ever_inside"] in ("True", "False")
            assert (record["scene_id"], record["target_category"], record["original_success"]) == (
                scene, target, row["success"]
            )
            records.append({
                "uid": row["episode_uid"], "success": int(row["success"]), "failure_reason": row["failure_reason"],
                "ever_inside": record["ever_inside"] == "True", "inside_decisions": int(record["total_inside"]),
                "source_result": row["final_result_path"], "source_start_line": int(row["result_start_line"]),
            })
        successes = sum(r["success"] for r in records)
        result["groups"][target] = {
            "total": len(records), "success": successes, "failure": len(records) - successes,
            "successes_entered": sum(r["ever_inside"] for r in records if r["success"]),
            "failures_entered": sum(r["ever_inside"] for r in records if not r["success"]),
            "records": records,
        }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
