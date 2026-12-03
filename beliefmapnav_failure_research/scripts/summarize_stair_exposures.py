"""Measure legal viewpoint distance at the first printed target-and-stair decision."""
import argparse
import json
import math
import statistics
from pathlib import Path

from build_episode_index import checksum
from probe_action_geometry import read_csv


def summarize(selected, geometry, radius):
    events = {row["episode_uid"]: row for row in selected}
    replay = {row["episode_uid"]: row for row in geometry}
    if (len(selected) != len(events) or len(geometry) != len(replay)
            or events.keys() != replay.keys() or any(r["success"] not in ("0", "1") for r in selected)):
        raise ValueError("Expected matching unique events and replayed episodes with binary outcomes")
    groups = {}
    for outcome in ("0", "1"):
        distances, unknown = {}, []
        total = 0
        for uid, event in events.items():
            if event["success"] != outcome:
                continue
            total += 1
            result = replay[uid]
            distance = result.get("center_estimated_distance_m")
            if (result["alignment"] != "endpoint_checks_passed" or distance is None
                    or result["stairs_agree"] is not True):
                unknown.append(uid)
                continue
            if (int(event["center_step"]) != result["center_step"] or distance < 0
                    or not math.isfinite(distance)):
                raise ValueError(f"Invalid first-event alignment in {uid}")
            distances[uid] = distance
        ds = list(distances.values())
        inside = sorted(k for k, d in distances.items() if d < radius)
        groups[outcome] = dict(selected=total, known=len(ds), unknown_uids=unknown,
                               inside_protocol_count=len(inside), inside_protocol_uids=inside,
                               within_one_m_inclusive=sum(d <= 1 for d in ds),
                               median_m=statistics.median(ds) if ds else None,
                               min_m=min(ds, default=None), max_m=max(ds, default=None))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "geometry", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--success-radius-m", required=True, type=float)
    args = parser.parse_args()
    if not math.isfinite(args.success_radius_m) or args.success_radius_m <= 0:
        parser.error("Expected a positive finite protocol radius")
    with args.geometry.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    groups = summarize(read_csv(args.pilot), records, args.success_radius_m)
    summary = dict(by_original_success=groups, radius_m=args.success_radius_m,
                   scope="First qualifying printed decision per episode; distance to the set of legal goal viewpoints.",
                   input_sha256={str(p): checksum(p) for p in (args.pilot, args.geometry, Path(__file__))})
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
