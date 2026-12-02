"""Locate historical Hydra runs and time measurements. Read installed versions at audit time."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from collections import defaultdict


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    with a.index.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    attempts = defaultdict(list)
    for r in rows:
        attempts[str(Path(r["stdout_path"]).parent)].append(r)
    hydra = {p: [] for p in attempts}
    for root in sorted({r["source_root"] for r in rows}):
        for path in (Path(root) / "outputs").glob("20??-??-??/*/.hydra/overrides.yaml"):
            # A job may use repeated overrides. Take the last video_dir value, as Hydra does.
            dirs = re.findall(r"(?m)^- habitat_baselines\.video_dir=(.+)$", path.read_text())
            if dirs:
                videos = Path(dirs[-1].strip())
                parent = str(videos.parent)
                if videos.name == "videos" and parent in hydra:
                    cfg = path.with_name("config.yaml")
                    hydra[parent].append(dict(overrides=str(path), overrides_sha256=sha(path),
                                              config=str(cfg), config_sha256=sha(cfg)))
    timings = []
    for attempt, group in attempts.items():
        d = Path(attempt)
        ec = d / "exit_code.txt"
        if ec.is_file() and ec.read_text().strip() == "0":
            tm = re.findall(rb"^ELAPSED_SECONDS=([0-9.]+)", (d / "stderr.log").read_bytes(), re.M)
            if len(tm) == 1:
                n = sum(int(r["action_print_count"]) for r in group)
                timings.append(dict(attempt=attempt, episodes=len(group), actions=n,
                                    elapsed_seconds=float(tm[0]), seconds_per_action=float(tm[0])/n))
    # Only allowlisted package metadata is queried. No simulator or inference imports.
    probe = """import importlib.metadata as m,json,sys,platform
names=['torch','numpy','habitat-lab','habitat-sim','cupy-cuda12x','open3d','Pillow']
print(json.dumps(dict(executable=sys.executable,python=sys.version,platform=platform.platform(),
                      packages={n:m.version(n) for n in names})))"""
    env = [json.loads(subprocess.check_output([x, "-c", probe])) for x in sorted({r["policy_python"] for r in rows})]
    data = dict(inspected_at=datetime.now(timezone.utc).isoformat(), index_sha256=sha(a.index),
                hydra=hydra, completed_attempt_timings=timings, installed_at_audit=env)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    if any(len(values) != 1 for values in hydra.values()):
        raise SystemExit("Review missing or ambiguous historical Hydra overrides")


if __name__ == "__main__":
    main()
