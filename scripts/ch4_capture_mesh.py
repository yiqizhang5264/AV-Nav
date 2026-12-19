"""Post-hoc audit of p53SfW6mjZe:42 exposures using the held-out instance mesh.

python -B scripts/ch4_capture_mesh.py RUNS PROBE VERIFY [NEW_OUTPUT.json]
World coordinates and sensor quaternions come from the frozen-action replay.
Projection tests framing only. Occlusion, identity and task success are separate.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(path.read_bytes())


def require(value, label):
    if not value:
        raise ValueError(f"Audit mismatch: {label}")


def rgb_hash(path):
    with Image.open(path) as image:
        rgb = np.asarray(image)
    require(rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8, path)
    # Match ch4_first_eval.rgb_digest, independent of PNG compression.
    return sha256(str((rgb.dtype.str, rgb[None].shape)).encode() + rgb.tobytes()).hexdigest()


def project(vertices, pose):
    rot = Rotation.from_quat(np.roll(pose["camera_wxyz"], -1)).as_matrix()
    x, y, z = ((vertices - pose["camera_world"]) @ rot).T
    valid = -z > 1.e-8
    f = 320 / math.tan(math.radians(39.5))
    u, v = 320 - f*x[valid]/z[valid], 240 + f*y[valid]/z[valid]
    inside = int(((0 <= u) & (u <= 640) & (0 <= v) & (v <= 480)).sum())
    bounds = [float(u.min()), float(v.min()), float(u.max()), float(v.max())] if u.size else None
    return dict(mesh_xyxy_px=bounds, inside=inside, outside=len(vertices)-inside,
                behind=int((~valid).sum()), mesh_fits=inside == len(vertices))


def audit(runs, probe, verify):
    ident = read(runs / "ch4_full_s42_20261218_a/run03/identity.json")
    raw = read(runs / "ch4_c_framing_20261219a/instance.json")
    vertices = np.asarray(raw["vertices"], dtype="<f8")
    digest = sha256(vertices.tobytes()).hexdigest()
    require(vertices.shape == (1165, 3) and
            digest == "f5410ba6bb5289aaa28e7a6449fafb53a236cdbc1b86fff7363cf2eadd84f270",
            "frozen mesh vertices")
    doc = read(verify / "results.json")
    require(doc["uid"] == "p53SfW6mjZe:42" and doc["instance"] == 561 and
            all(doc[k] == ident[k] for k in ("shard_sha256", "episode_sha256")), "episode")
    cam = doc["camera"]
    require((cam["width"], cam["height"], cam["hfov"], cam["sensor_subtype"])
            == (640, 480, 79, "PINHOLE"), "camera")
    checks = {x["t"]: x for x in read(verify / "checked.json") if "slot" in x}
    events = [json.loads(line) for line in (probe / "active/events.jsonl").read_bytes().splitlines()]
    report = read(probe / "report.json")
    actions = [e["action"] for e in events if e["event"] == "executed"]
    require(actions == report["actions"] and events[0]["t"] == doc["trigger_t"], "actions")
    rows = []
    for event in events:
        if event["event"] != "exposure":
            continue
        t, slot, name = event["t"], event["slot"], event["name"]
        match = re.fullmatch(r"[\w.-]+_r(\d+)_([ABC])_(\d+)_t(\d+)", name)
        require(match and match[2] == slot and int(match[4]) == t, name)
        step = t - doc["trigger_t"]
        branch = doc["branches"][f"t{t}"]
        check = checks.pop(t)
        require(branch["trigger_rgb_exact"] and branch["exposure_t"] == t and
                0 <= step <= len(actions) and branch["actions"] == actions[:step], name)
        require(check["png_verified"] and check["slot"] == slot and
                check["check"] == event["check"]["valid"] and
                check["target_pixels"] == branch["target_pixels"] and
                check["edge"] == any(branch["edge_pixels_LRTB"]), name)
        require(rgb_hash(probe / "active" / f"{name}.png") == branch["rgb_hash"] ==
                rgb_hash(verify / f"t{t}.png"), name)
        pose = branch["actual"]
        require(math.dist(pose["xy"], event["actual"]) < .001, name)
        rows.append(dict(t=t, station=slot, round=int(match[1]), attempt=int(match[3]),
                         accepted=check["check"], goal=event["goal"], actual=pose["xy"],
                         goal_error_m=math.dist(pose["xy"], event["goal"]),
                         yaw=pose["yaw_deg"], pitch=pose["pitch_deg"], motion_exact=branch["motion_exact"],
                         rgb_hash=branch["rgb_hash"], hash_verified=True, target_pixels=branch["target_pixels"],
                         edge_pixels_LRTB=branch["edge_pixels_LRTB"], sides_clear=branch["side_bands_clear"],
                         **project(vertices, pose)))
    require(not checks, "unmatched checked exposures")
    return dict(uid=doc["uid"], instance=doc["instance"], episode_sha256=doc["episode_sha256"],
                vertex_sha256=digest, vertices=len(vertices), commit=report.get("commit"),
                termination=report.get("why"), exposures=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("runs", "probe", "verify"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    result = json.dumps(audit(args.runs, args.probe, args.verify), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as fp:
            fp.write(result + "\n")
    else:
        print(result)
