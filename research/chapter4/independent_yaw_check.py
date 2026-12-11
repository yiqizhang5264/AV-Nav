"""Cost-limited orientation opportunity, evaluated on every archived level yaw sweep."""
import argparse
import hashlib
import json
from pathlib import Path


def summarize(path):
    data = json.loads(path.read_bytes())
    goal_ids = {str(goal["semantic_id"]) for goal in data["goals"]}
    output = {}
    for step, rows in sorted(data["sweeps"].items(), key=lambda item: int(item[0])):
        by_yaw = {row["right_deg"]: row for row in rows}
        if len(rows) != 12 or set(by_yaw) != set(range(0, 360, 30)):
            raise ValueError("Expected a complete 30-degree sweep")
        totals = {}
        for yaw, row in by_yaw.items():
            if set(row["by_instance"]) != goal_ids or len(row["rgb_sha"]) != 64:
                raise ValueError("Incomplete observation")
            totals[yaw] = sum(row["by_instance"].values())
        upper = []
        for budget in range(7):
            available = [yaw for yaw in by_yaw if min(yaw, 360-yaw) // 30 <= budget]
            best = max(totals[yaw] for yaw in available)
            upper.append({"budget_of_30deg_turns_from_level": budget, "allowed_headings": len(available),
                          "oracle_target_pixels": best, "best_headings": [yaw for yaw in available if totals[yaw] == best]})
        output[step] = {"pixels_by_right_yaw_deg": totals, "level_forward": totals[0], "budget_curve": upper}
    return {"uid": data["uid"], "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "dataset_sha256": data["dataset_sha256"], "method": data["method"], "sweeps": output,
            "scope": "Oracle visibility ceiling using rendered legal-target pixels. Counts for yaw only after restoring horizontal pitch. Three archived, previously diagnosed poses in one other scene. No source mask/posterior stored for testing the frozen view rankers. No recognition or terminal outcome implied."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(summarize(args.summary), handle, indent=2)
