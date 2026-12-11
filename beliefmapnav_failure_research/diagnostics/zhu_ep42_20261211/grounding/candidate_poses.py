"""Build candidate camera extrinsics from the current t262 sensor and action model.

The prospective table never inspects alternative-view images, poses or semantics.
The separate replay table compares the proposed poses against recorded Habitat steps.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


FWD, LEFT, RIGHT = 1, 2, 3
MOUNT_HEIGHT_M = 0.88
DATASET_START_XYZ = np.array([-0.02955, 3.40481, 1.02572])
DATASET_START_WXYZ = np.array([-0.76002, 0, 0.6499, 0])
OPENCV_TO_HABITAT = np.diag([1., -1., -1.])


def mat_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])


def yaw(q):
    q = np.asarray(q) / np.linalg.norm(q)
    assert abs(q[1]) + abs(q[3]) < 1e-6
    return 2 * np.arctan2(q[2], q[0])


def body_in_episode(point):
    rel = mat_y(yaw(DATASET_START_WXYZ)).T @ (point - DATASET_START_XYZ)
    return np.array([-rel[2], -rel[0]])


def action_sets():
    for label, turn in (("left", LEFT), ("right", RIGHT)):
        for n in (1, 2):
            yield label + str(30 * n), [turn] * n
    yield "original_forward", [FWD]
    for n in (1, 2, 4):
        for label, terminal in (("same", []), ("left", [LEFT])):
            yield f"retreat{n}_{label}", [RIGHT] * 6 + [FWD] * n + [LEFT] * 6 + terminal
    for label, turn, undo in (("left", LEFT, RIGHT), ("right", RIGHT, LEFT)):
        for n in (1, 2):
            yield f"side_{label}{n}", [turn] * 3 + [FWD] * n + [undo] * 3 + [LEFT]


def pose_fields(cam, angle, body, anchor_cam, anchor_angle):
    r = mat_y(angle) @ OPENCV_TO_HABITAT
    r0 = mat_y(anchor_angle) @ OPENCV_TO_HABITAT
    # Column-vector homogeneous transform: candidate camera CV -> anchor camera CV.
    t = np.eye(4)
    t[:3, :3] = r0.T @ r
    t[:3, 3] = r0.T @ (cam - anchor_cam)
    front = r[:, 2]
    # World headings measured from -Z toward +X (right-positive).
    heading = np.degrees(np.arctan2(front[0], -front[2]))
    return dict(camera_world_xyz_m=cam.tolist(), body_world_xyz_m=body.tolist(),
                body_episode_forward_left_m=body_in_episode(body).tolist(),
                optical_forward_world_xyz=front.tolist(),
                world_heading_deg_from_minus_z_toward_plus_x=float(heading),
                camera_to_t262_opencv=t.tolist())


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("views", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    records = json.loads(a.views.read_bytes())
    source = next(v for v in records if v["name"] == "history_262")
    cam0, body0 = map(np.array, [source["camera_position"], source["world_position"]])
    a0 = yaw(source["camera_wxyz"])
    assert np.allclose(cam0-body0, [0, MOUNT_HEIGHT_M, 0], atol=2e-6)
    cand = []
    for name, acts in action_sets():
        cam, angle = cam0.copy(), a0
        for act in acts:
            if act == FWD:
                cam += mat_y(angle) @ np.array([0, 0, -0.25])
            else:
                angle += np.deg2rad(30 if act == LEFT else -30)
        body = cam - (cam0-body0)
        cand.append(dict(name=name, actions=acts, **pose_fields(cam, angle, body, cam0, a0)))
    a.out.mkdir(parents=True, exist_ok=True)
    candidate_out = a.out / "candidate_camera_poses.json"
    write(candidate_out, dict(frame="t262 camera OpenCV x right, y down, z forward; distances in metres",
          header="Prospective ideal 0.25m/30deg commands on current horizontal floor; any blocked translation is unknown until navigation.",
          source_uid="p53SfW6mjZe:42", step=262,
          start=pose_fields(cam0, a0, body0, cam0, a0), candidates=cand))
    verify = []
    for proposal in cand:
        v = next(r for r in records if r["name"] == proposal["name"])
        assert v["actions"] == proposal["actions"] and v["prefix_rgb_sha256"] == source["rgb_sha256"]
        cm, bd = map(np.array, [v["camera_position"], v["world_position"]])
        assert np.allclose(cm-bd, cam0-body0, atol=2e-6)
        measured = pose_fields(cm, yaw(v["camera_wxyz"]), bd, cam0, a0)
        goal = np.array(proposal["camera_world_xyz_m"])
        center_error = float(np.linalg.norm(cm-goal))
        d = np.dot(measured["optical_forward_world_xyz"], proposal["optical_forward_world_xyz"])
        orientation_error = float(np.rad2deg(np.arccos(np.clip(d, -1, 1))))
        assert orientation_error <= 0.001
        verify.append(dict(name=v["name"], **measured, measured_camera_q_wxyz=v["camera_wxyz"],
                       actions=v["actions"], rgb_sha256=v["rgb_sha256"], path_m=v["path"],
                       translation_m=v["translation"], nominal_position_error_m=center_error,
                       nominal_heading_error_deg=orientation_error))
    write(a.out / "measured_camera_poses.json",dict(
          source_views_sha256=hashlib.sha256(a.views.read_bytes()).hexdigest(),
          candidate_sha256=hashlib.sha256(candidate_out.read_bytes()).hexdigest(),
          purpose="Post-selection evaluation only. Displacement clipping here is evidence of a failed nominal pose, even though a new rendered view exists.",
          measured=verify))
    print(f"{len(verify)} cameras; clipped poses >0.02m:",
          [(v["name"], v["nominal_position_error_m"]) for v in verify if v["nominal_position_error_m"] > 0.02])


if __name__ == "__main__":
    main()
