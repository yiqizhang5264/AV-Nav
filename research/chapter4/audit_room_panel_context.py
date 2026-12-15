"""Measure local label disagreement on archived room panels, never infer true room IDs."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np


def decode_centres(frame):
    """The deployed room layer draws radius-3 disks at 5 px spacing, origin (500, 500)."""
    image = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (1000, 7733, 3):
        raise ValueError("Unexpected debug panel dimensions")
    palette = cv2.applyColorMap(
        np.linspace(0, 255, 10, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_JET
    ).reshape(10, 3).astype(np.float32)
    legend = image[15:300:30, -185].astype(np.float32)
    if np.max(np.abs(legend - palette)) > 24:
        raise ValueError("Unexpected category legend")
    panel = image[:, -1200:-200]
    centres = panel[::5, ::5].astype(np.float32)
    distance = np.linalg.norm(centres[:, :, None] - palette, axis=3)
    labels = distance.argmin(axis=2)
    nearest = distance.min(axis=2)
    # With a 25-unit radius the two closest palette balls remain disjoint.
    return labels, nearest, int((centres.min(axis=2) < 150).sum())


def neighborhood(labels, distance, tolerance, min_votes):
    valid = distance <= tolerance
    counts = np.zeros(labels.shape + (10,), dtype=np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    for label in range(10):
        mask = (valid & (labels == label)).astype(np.uint8)
        counts[:, :, label] = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
    most = counts.argmax(axis=2)
    supported = valid & (counts.max(axis=2) >= min_votes)
    isolated = supported & (most != labels)
    bathroom = supported & (most == 3)
    bedroom_island = bathroom & (labels == 7)
    return {
        "readable": int(valid.sum()),
        "strong_neighbor_vote": int(supported.sum()),
        "different_from_vote": int(isolated.sum()),
        "bathroom_vote": int(bathroom.sum()),
        "bedroom_inside_bathroom_vote": int(bedroom_island.sum()),
        "bathroom_inside_bedroom_vote": int((supported & (most == 7) & (labels == 3)).sum()),
        "other_inside_bathroom_vote": int((bathroom & isolated & (labels != 7)).sum()),
        "examples_row_col_px": (np.argwhere(bedroom_island)[:3] * 5).tolist(),
    }


def audit(root, out):
    review = root / "diagnostics/room_search_20261208"
    samples = review / "paired5_room_raw.json"
    meta = json.loads((review / "paired5_room_summary.json").read_text())
    digest = sha256(samples.read_bytes()).hexdigest()
    if digest != meta["raw_sha256"]:
        raise ValueError("Changed sampling plan")
    with (root / "data/episode_master_index.csv").open(encoding="utf-8-sig") as stream:
        index = {row["episode_uid"]: row for row in csv.DictReader(stream)}
    rows = []
    for uid, steps in json.loads(samples.read_text()).items():
        episode = index[uid]
        if len(set(s["t"] for s in steps)) != len(steps):
            raise ValueError(f"Duplicate frame in {uid}")
        for step in steps:
            path = Path(episode["image_dir"]) / f"{step['t']}.jpg"
            raw = path.read_bytes()
            labels, distances, painted = decode_centres(raw)
            row = dict(uid=uid, t=step["t"], target=episode["target_category"],
                       success=episode["success"], path=str(path),
                       jpg_sha256=sha256(raw).hexdigest(), painted=painted, tests={})
            for tolerance in (15, 25):
                for votes in (5, 6):
                    row["tests"][f"radius{tolerance}_votes{votes}"] = neighborhood(
                        labels, distances, tolerance, votes)
            rows.append(row)
    summaries = {}
    for key in rows[0]["tests"]:
        totals = Counter()
        affected = set()
        for row in rows:
            result = row["tests"][key]
            totals.update({name: n for name, n in result.items() if isinstance(n, int)})
            if result["bedroom_inside_bathroom_vote"]:
                affected.add(row["uid"])
                totals["frames_with_bedroom_inside_bathroom_vote"] += 1
        summaries[key] = dict(totals=totals, affected_uids=sorted(affected))
    result = dict(scope="2D debug panel only. Repeated frames are correlated. No localization, room ground truth or policy intervention.",
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  sample_sha256=digest, episodes=len(set(row["uid"] for row in rows)),
                  frames=len(rows), painted=sum(r["painted"] for r in rows),
                  summaries=summaries, rows=rows)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "audit.json").open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    audit(args.root, args.out)
