"""Join the original pitch actions to CPU-replayed body coordinates and two map distance conventions."""
import argparse
import csv
from collections import Counter
import hashlib
from itertools import groupby, islice
import json
from pathlib import Path
import re
import sys

import cv2
import habitat_sim as hs
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(root, uid, result):
    sys.path[:0] = [str(root / "scripts"), str(root / "diagnostics/room_search_20261208")]
    import probe_action_geometry as geometry
    import probe_habitat_motion as motion
    from replay_full_opportunities import run_config
    from audit_route_camera import policy_xy

    master = root / "data/episode_master_index.csv"
    with master.open() as stream:
        row, = [r for r in csv.DictReader(stream) if r["episode_uid"] == uid]
    log = Path(row["stdout_path"])
    begin, end = int(row["stdout_start_line"]), int(row["stdout_end_line"])
    with log.open() as stream:
        lines = list(enumerate(islice(stream, begin - 1, end), begin))
    actions = []
    pitch = 0
    pattern = re.compile(r"Step: (\d+) \| Mode: (\w+) \| Action: (\d+)")
    changes = []
    printed_stair = []
    for lineno, line in lines:
        match = pattern.search(line)
        if match:
            t, mode, action = match.groups()
            assert int(t) == len(actions)
            actions.append(dict(t=int(t), mode=mode, action=int(action), pitch_before=pitch, line=lineno))
            pitch += {4: 30, 5: -30}.get(int(action), 0)
        stick = re.search(r"Distance Change: ([0-9.e+-]+) and Stick Step (\d+)", line)
        if stick:
            changes.append(dict(t=len(actions), delta=float(stick[1]), count=int(stick[2]), line=lineno))
        if "Stair upper 50% points:" in line or "min_dis_to_upstair:" in line:
            printed_stair.append(dict(t=len(actions), line=lineno, message=line.strip()))
    ids = geometry.read_actions(row)
    assert [a["action"] for a in actions] == ids
    run, flat, cfg_info = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    assert all(float(flat["habitat.task.actions." + k + ".tilt_angle"]) == 30 for k in ("look_up", "look_down"))
    ep, mesh, _, groups, dataset_sha = geometry.episode_geometry(row, run)
    cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
    assert not cfg.sim_cfg.create_renderer and not cfg.agents[0].sensor_specifications
    with hs.Simulator(cfg) as engine:
        poses = motion.run_motion(engine, ep, ids)
        dist = geometry.distance_query(hs, engine.pathfinder, np.concatenate([g[2] for g in groups]))
        terminal_error = abs(dist(poses[-1]) - json.loads(row["metrics_json"])["distance_to_goal"])
    assert terminal_error < 0.005
    map_results = []
    # The first debug panel is the 640x480 RGB rescaled to height 1000. Next comes the 1000² obstacle map.
    for t in (28, 36, 243, 244, 245, 246, 300, 400, 499):
        image = Path(row["image_dir"]) / f"{t}.jpg"
        jpg = cv2.imread(str(image))
        assert jpg.shape[:2] in ((1000, 7733), (1000, 2333))
        panel = cv2.flip(jpg[:, 1333:2333], 0).astype(np.int16)
        delta = np.max(np.abs(panel - np.array([128, 0, 128])), axis=2)
        xy = policy_xy(ep, poses[t])
        pixel = np.rint(xy[::-1] * 20).astype(int) + 500
        pixel[0] = 1000 - pixel[0]
        per_tolerance = []
        for tol in (14, 25, 45):
            rc = np.argwhere(delta <= tol)
            if not len(rc):
                continue
            per_tolerance.append(dict(tol=tol, visible_pixels=len(rc),
                implementation_L1_px=int(np.abs(rc - pixel).sum(axis=1).min()),
                consistent_L1_px=int(np.abs(rc - pixel[::-1]).sum(axis=1).min())))
        map_results.append(dict(t=t, filename=str(image), sha256=digest(image), robot_xy=xy.tolist(),
                                map_pixel_xy=pixel.tolist(), distances_to_visible_purple=per_tolerance))
    # The orange 5-pixel-radius ring is drawn at the integer truncation of the upstairs centroid.
    # A narrow colour interval separates this ring from the path/agent drawn on top of the map.
    # Retain the bounding rectangle for each observation, and suppress ambiguous rings.
    stair_frontiers = []
    for t in range(243, len(actions)):
        path = Path(row["image_dir"]) / f"{t}.jpg"
        jpg = cv2.imread(str(path))
        panel = cv2.flip(jpg[:, 1333:2333], 0)
        mask = cv2.inRange(panel, np.array([0, 93, 220]), np.array([35, 163, 255]))
        rc = np.argwhere(mask)
        info = dict(t=t, surviving_pixels=len(rc))
        if len(rc):
            low, high = rc.min(axis=0), rc.max(axis=0)
            spans = high - low
            info["spans_rc"] = spans.tolist()
            if len(rc) >= 10 and np.all(spans >= 9) and np.all(spans <= 12):
                xy = policy_xy(ep, poses[t])
                px = xy[::-1] * 20 + 500
                px[0] = 1000 - px[0]
                centre_xy = (low + high)[::-1] / 2
                info.update(centre_xy=centre_xy.tolist(), distance_m=float(np.linalg.norm(centre_xy-px)/20))
        stair_frontiers.append(info)
    modes = []
    for mode, portion in groupby(actions, lambda a: a["mode"]):
        p = list(portion)
        modes.append(dict(mode=mode, start_t=p[0]["t"], end_t=p[-1]["t"], first_line=p[0]["line"],
                          last_line=p[-1]["line"], counts=Counter(a["action"] for a in p)))
    summary = dict(uid=uid, config=cfg_info, master_sha256=digest(master), dataset_sha256=dataset_sha,
        stdout=str(log), start_line=begin, end_line=end, data_version=row["source_root"],
        result_file=row["final_result_path"], result_line=row["result_start_line"],
        modes=modes, actions=actions, staircase_cues=printed_stair, nonprogress=changes,
        centroid=Counter(line.strip() for _,line in lines if "Reach_stair_centroid:" in line),
        replay_end_error_m=terminal_error, map=map_results, stair_frontiers=stair_frontiers,
        metrics=json.loads(row["metrics_json"]))
    with result.open("x") as stream:
        json.dump(summary, stream, indent=1, allow_nan=False)
    for r in map_results:
        print(r["t"], r["map_pixel_xy"], r["distances_to_visible_purple"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("uid")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    inspect(args.root.resolve(), args.uid, args.out)
