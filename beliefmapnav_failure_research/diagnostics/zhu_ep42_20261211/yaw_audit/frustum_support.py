"""Test whether an association could use any t262 measured candidate points in a new camera frustum."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def projection(points, camera, width=640, height=480, hfov=79.0):
    eye = np.asarray(camera["camera_world_xyz_m"])
    forward = np.asarray(camera["optical_forward_world_xyz"])
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0., 1., 0.])
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    coords = (points-eye) @ np.stack((right, up, forward), axis=1)
    depth = coords[:, 2]
    focal = width/(2*np.tan(np.deg2rad(hfov/2)))
    positive = depth > 0
    inside = positive & (abs(coords[:,0])*focal < depth*width/2) & (abs(coords[:,1])*focal < depth*height/2)
    yaw = np.rad2deg(np.arctan2(coords[:,0],depth))
    return inside, yaw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("input_npz","poses","ranks","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    poses=json.loads(args.poses.read_bytes())
    scores={r["name"]:r["mean"] for r in json.loads(args.ranks.read_bytes())["groups"]["ground"]}
    with np.load(args.input_npz, allow_pickle=False) as archive:
        points=archive["world_points"]
    original, yaw=projection(points,poses["start"])
    assert original.all()
    rows=[]
    for camera in poses["candidates"]:
        visible,_=projection(points,camera)
        rows.append(dict(name=camera["name"],actions=len(camera["actions"]),count=int(visible.sum()),
                         fraction=float(visible.mean()),official_mean=scores[camera["name"]]))
    eligible=[row for row in rows if row["count"]>0 and row["official_mean"] is not None]
    best=max(eligible,key=lambda row:row["official_mean"])
    result=dict(input_sha256=hashlib.sha256(args.input_npz.read_bytes()).hexdigest(),
                poses_sha256=hashlib.sha256(args.poses.read_bytes()).hexdigest(),
                n_points=len(points), horizontal_bearing_degrees_right_positive=[float(yaw.min()),float(yaw.max())],
                candidate_results=rows, winner_with_nonempty_projection_required=best,
                qualification="Frustum membership only; physical occlusion is not tested. This is a retrospective mechanism check on an already studied episode.")
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(result["horizontal_bearing_degrees_right_positive"])
    print([(row["name"],row["count"]) for row in rows])
    print("highest original mean retaining any observed point:",best["name"])


if __name__=="__main__":
    main()
