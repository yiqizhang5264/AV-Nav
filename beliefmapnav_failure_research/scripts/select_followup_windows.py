"""Derive explicitly chosen, post-hoc windows from a frozen decision pilot."""
import argparse
import csv
import json
from pathlib import Path

from build_episode_index import checksum
from prepare_review_packets import six_steps, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--window", nargs=4, metavar=("UID", "FIRST", "CENTER", "LAST"),
                        action="append", required=True)
    args = parser.parse_args()
    with args.pilot.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_uid = {r["episode_uid"]: r for r in rows}
    if len(by_uid) != len(rows) or len(set(w[0] for w in args.window)) != len(args.window):
        parser.error("Each UID must be unique within each manifest")
    selected = []
    for uid, first, center, last in args.window:
        if uid not in by_uid:
            parser.error(f"Unknown pilot UID {uid}")
        times = list(map(int, (first, center, last)))
        if times[-1] >= int(by_uid[uid]["policy_actions"]):
            parser.error(f"Window exceeds the action interval for {uid}")
        six_steps(*times)
        row = by_uid[uid].copy()
        for field, value in zip(("first_window_step", "center_step", "last_window_step"), times):
            row["original_" + field] = row[field]
            row[field] = value
        selected.append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "pilot.csv", selected)
    (args.out / "selection.json").write_text(json.dumps(dict(parent=str(args.pilot),
        parent_sha256=checksum(args.pilot), windows=args.window, sampling="targeted_post_hoc"),
        indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
