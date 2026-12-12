"""Re-render a registered turn and its equal-action control, verifying the original RGB-D hashes."""
import argparse
import csv
import fcntl
import gzip
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from near_view_forks import common
from source_pair import ROOT, digest, save


def run(args):
    path, = (args.base / "route_memory_yaw01").glob("*_" + args.uid.replace(":", "_") + ".json")
    record = json.loads(path.read_text())
    choice = path.parent / "choices" / path.name
    frozen = json.loads(choice.read_text())
    if digest(choice) != record["choice_sha"] or record["actions"] != frozen["actions"]:
        raise ValueError("Pre-action registration changed")
    turn = record["actions"]["spatial"]
    if not turn:
        raise ValueError("The registered choice stayed put")
    t = frozen["t"]
    with (ROOT / "data/episode_master_index.csv").open(encoding="utf-8-sig", newline="") as stream:
        row = next(item for item in csv.DictReader(stream) if item["episode_uid"] == args.uid)
    with gzip.open(ROOT / "diagnostics/module_events_02/timeline.jsonl.gz", "rt") as stream:
        seq = next(q["rows"] for q in map(json.loads, stream) if q["episode_uid"] == args.uid)
    lib, _, _ = common(args)
    n = abs(turn)
    panels = [
        ("yaw0", "Source", []),
        ("ordinary" + str(n), "Original route", [s["action"] for s in seq[t:t + n]]),
        ("yaw" + str(turn), "Turn toward remembered surface", [3 if turn > 0 else 2] * n),
    ]
    if len(panels[1][2]) != n or 0 in panels[1][2]:
        raise ValueError("A complete equal-cost control is required for this figure")
    while True:
        priority = args.lock.with_suffix(".priority")
        if priority.exists() or lib.v.free_gpu_mib(args.gpu) < 6144:
            time.sleep(5)
            continue
        with args.lock.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if priority.exists() or lib.v.free_gpu_mib(args.gpu) < 6144:
                continue
            sim, episode, _, _, tilt, _, _ = lib.setup(row, args.gpu)
            images = {}
            try:
                agent = sim.get_agent(0)
                for name, _, actions in panels:
                    lib.v.set_start(agent, episode)
                    for step in seq[:t]:
                        lib.h.actuate(agent, step["action"], tilt)
                    for action in actions:
                        lib.h.actuate(agent, action, tilt)
                    obs = sim.get_sensor_observations()
                    image = lib.v.rgb_only(obs)
                    end = record["endpoints"][name]
                    if lib.v.sha(image.tobytes()) != end["rgb_sha"] or lib.v.sha(obs["depth"].tobytes()) != end["depth_sha"]:
                        raise ValueError("Rendered camera differs from registered endpoint: " + name)
                    images[name] = image.copy()
            finally:
                sim.close()
            break

    args.out.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.25), constrained_layout=True)
    metadata = []
    for ax, (name, title, actions) in zip(axes, panels):
        end = record["endpoints"][name]
        top = end["detection"].get("top")
        pixels = max(end["gt"].values(), default=0)
        ax.imshow(images[name])
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.set_xlabel(f"{len(actions)} actions   |   {pixels:,} target pixels", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if top:
            x1, y1, x2, y2 = top["xyxy"]
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.8, ec="#fed766"))
            ax.text(x1 + 3, max(y1 + 15, 18), f"YOLO {top['confidence']:.3f}", color="black",
                    fontsize=9, bbox=dict(facecolor="#fed766", edgecolor="none", pad=2))
        metadata.append(dict(endpoint=name, actions=actions, rgb=end["rgb_sha"], depth=end["depth_sha"],
                             largest_legal_instance_pixels=pixels, detection=top))
    fig.suptitle(f"{args.uid}   /   t={t}   /   {row['target_category']}", fontsize=14, weight="bold")
    fig.savefig(args.out / "route_memory_observation.png", dpi=150)
    plt.close(fig)
    save(args.out / "evidence.json", dict(uid=args.uid, time=t, code=digest(Path(__file__)),
         source=digest(path), choices=digest(choice), panels=metadata,
         scope="Illustrative case selected after aggregated outcomes. Target pixels from semantic evaluation only."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uid")
    for field in ("base", "library", "lock", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--gpu", type=int, default=2)
    run(parser.parse_args())
