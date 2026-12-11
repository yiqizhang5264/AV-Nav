"""Evaluate spherical scanning poses against the registered Habitat ground camera.

Reference only: the navmesh is used to audit physical feasibility, not for acquisition.
Exact membership needs correct sensor height, quantized heading/pitch and navigation.
Any replacement pose must be rescored using its own image geometry.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def save(path, result):
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--views", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--transform", type=Path)
    p.add_argument("--eyes", type=Path, help="Optional [N,3] normalized actual author-generated eyes, indexed from zero")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runtime = args.root / "experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json"
    scripts = args.root / "checkout/beliefmapnav_failure_research/scripts"
    sys.path[:] = [str(scripts), *filter(None, json.loads(runtime.read_text())["paths"])]
    import habitat_sim as hs
    import numpy as np
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from runtime_summary import extract_config

    assert hs.__version__.split("+")[0] == "0.2.5"
    store = json.loads(args.candidates.read_bytes())
    vv = json.loads(args.views.read_bytes())
    origin = next(r for r in vv if r["name"] == "history_262")
    init = np.array(origin["world_position"])
    mount = np.array(origin["camera_position"]) - init
    rows = geo.read_csv(args.root / "data/episode_master_index.csv")
    row = next(r for r in rows if r["episode_uid"] == store["source_uid"])
    config_path = Path(row["provenance_path"]).with_name("stderr.log")
    cfg = geo.settings(config_path)
    flat, _ = extract_config(config_path)
    tilt = flat["habitat.task.actions.look_up.tilt_angle"]
    assert cfg["turn_deg"] == tilt == flat["habitat.task.actions.look_down.tilt_angle"] == 30
    ep, mesh, _, _, dataset_hash = geo.episode_geometry(row, cfg)
    cfg_native, requested_navmesh = motion.create_config(hs, row, ep, mesh, cfg, flat)
    engine = hs.Simulator(cfg_native)
    finder = engine.pathfinder
    mesh_hash = geo.checksum(mesh)
    raw_actions = geo.read_actions(row)
    assert len(raw_actions) == 500
    action_sha = hashlib.sha256(bytes(raw_actions)).hexdigest()
    expected = json.loads(args.views.with_name("render.json").read_bytes())
    assert action_sha == expected["action_hash"] and dataset_hash == expected["dataset_hash"]
    pre = motion.run_motion(engine, ep, raw_actions[:262])[-1]
    delta = float(np.linalg.norm(pre-init))
    if delta > .02:
        raise ValueError(f"Native t262 motion disagrees with registered RGB-D simulation by {delta}m")
    h0 = store["start"]["world_heading_deg_from_minus_z_toward_plus_x"]
    errs = []
    # Restore each prefix by executing native physics-disabled controls. In
    # particular, use the navmesh built by the original agent-height/radius
    # configuration; the distributed basis.navmesh alone differs in this scene.
    for c in store["candidates"]:
        view = next(r for r in vv if r["name"] == c["name"])
        trajectory = motion.run_motion(engine, ep, raw_actions[:262]+c["actions"])[262:]
        e = float(np.linalg.norm(trajectory[-1] - view["world_position"]))
        displacements = np.linalg.norm(np.diff(trajectory, axis=0),axis=1)
        attempts = [(i+1,float(d)) for i,(a,d) in enumerate(zip(c["actions"],displacements)) if a==1]
        errs.append(dict(name=c["name"], independent_suffix_position_error_m=e,
                       forwards_actual_travel_m=attempts, measured_minus_nominal_m=float(
                           np.linalg.norm(trajectory[-1]-c["body_world_xyz_m"]))))
    assert max(r["independent_suffix_position_error_m"] for r in errs) < .002
    result = dict(uid=store["source_uid"], data_hash=dataset_hash, actions_sha256=action_sha,
            source_navmesh_path=str(mesh), source_navmesh_hash=mesh_hash,
            requested_navmesh=motion.describe_mesh_settings(requested_navmesh),
            effective_navmesh=motion.describe_mesh_settings(finder.nav_mesh_settings),
            habitat=hs.__version__, native_movement=cfg, tilt_deg=float(tilt),
            anchor_body_error_m=delta, ground_replay=errs)
    if args.transform:
        transform = json.loads(args.transform.read_bytes())
        center = np.asarray(transform["center_world_m"])
        scale = float(transform["scale_per_m"])
        assert center.shape == (3,) and scale > 0
        if args.eyes:
            eyes = np.asarray(json.loads(args.eyes.read_bytes()), dtype=float)
            origin_eyes = str(args.eyes)
        else:
            # Fallback reproduces deterministic lattice order, never a randomized pool.
            i = np.arange(120, dtype=np.float32)
            angle = 2 * np.pi * i / ((1 + 5 ** .5) / 2)
            z = 1 - 2*(i + .5)/len(i)
            r = np.sqrt(1-z*z)
            eyes = np.stack([r*np.cos(angle), r*np.sin(angle), z], axis=-1) * 2.5
            origin_eyes = "NumPy reproduction of unrotated 120-sample Fibonacci lattice, normalized radius 2.5"
        assert eyes.ndim == 2 and eyes.shape[1]==3
        triangles = np.asarray(finder.build_navmesh_vertices(),dtype=float).reshape(-1,3,3)
        # A level patch has all three vertices near the anchor floor.
        triangles = triangles[(abs(triangles[:,:,1]-init[1]) <= .05).all(axis=1)]
        tri_xz = triangles[:,:,[0,2]]
        edge = np.roll(tri_xz,-1,axis=1) - tri_xz
        edge_norm2=np.sum(edge**2,axis=2)
        def closest_level_patch(xz):
            off = xz - tri_xz
            side = edge[:,:,0]*off[:,:,1] - edge[:,:,1]*off[:,:,0]
            area2 = np.abs(np.cross(tri_xz[:,1]-tri_xz[:,0],tri_xz[:,2]-tri_xz[:,0]))
            inside = ((side.min(axis=1)>=-1e-9)|(side.max(axis=1)<=1e-9)) & (area2>1e-9)
            t = np.clip(np.sum(off*edge,axis=2)/np.maximum(1e-15,edge_norm2),0.,1.)
            endpoints = tri_xz+t[:,:,None]*edge
            near_idx = np.argmin(np.sum((endpoints-xz)**2,axis=2),axis=1)
            idx=np.arange(len(triangles))
            best_xz=endpoints[idx,near_idx]
            best_xz[inside]=xz
            distances=np.linalg.norm(best_xz-xz,axis=1)
            lower=float(distances.min())
            for it in np.argsort(distances,kind="stable")[:128]:
                a,b,c=triangles[it]
                mat=np.column_stack([(b-a)[[0,2]],(c-a)[[0,2]]])
                if abs(np.linalg.det(mat))<=1e-10:
                    continue
                w=np.linalg.solve(mat,best_xz[it]-a[[0,2]])
                hit=a+w[0]*(b-a)+w[1]*(c-a)
                route=hs.ShortestPath()
                route.requested_start,route.requested_end=init.astype(np.float32),hit.astype(np.float32)
                if finder.find_path(route) and np.isfinite(route.geodesic_distance) and max(
                        abs(float(pt[1]-init[1])) for pt in route.points)<=.05:
                    return dict(lower_bound_any_level_patch_xz_m=lower,
                             horizontal_shift_m=float(distances[it]),body_world_m=hit.tolist(),
                             path_m=float(route.geodesic_distance))
            return dict(lower_bound_any_level_patch_xz_m=lower,body_world_m=None)
        checks = []
        for i,eye in enumerate(eyes):
            world = center + eye/scale
            direction = -eye/np.linalg.norm(eye)
            # Preserve the exact spherical request. The only tolerated snap here
            # is submillimetre navmesh precision, never another floor or free cell.
            desired = world-mount
            foot = np.asarray(finder.snap_point(desired.astype(np.float32)),dtype=float)
            finite = np.isfinite(foot).all()
            height_error = abs(float(foot[1]-desired[1])) if finite else None
            planar_error = float(np.linalg.norm((foot-desired)[[0,2]])) if finite else None
            p = float(np.rad2deg(np.arcsin(direction[1])))
            h = float(np.rad2deg(np.arctan2(direction[0],-direction[2])))
            hd = float((h-h0+180)%360-180)
            herr = abs(hd - cfg["turn_deg"]*round(hd/cfg["turn_deg"]))
            perr = abs(p - tilt*round(p/tilt))
            req = hs.ShortestPath()
            path_m, max_y = None,None
            ground_supported = finite and height_error <= .001 and planar_error <= .001
            if ground_supported:
                req.requested_start, req.requested_end = init.astype(np.float32),foot.astype(np.float32)
                if finder.find_path(req) and np.isfinite(req.geodesic_distance):
                    path_m = float(req.geodesic_distance)
                    max_y = max(abs(float(pt[1]-init[1])) for pt in req.points)
            # Same-level test uses this region's horizontal t262 support surface.
            # A step onto a different level, including stairs, is not treated as equivalence.
            same_level = bool(path_m is not None and max_y <= .05)
            necessary = bool(ground_supported and same_level and herr<=.02 and perr<=.02)
            # Separate hypothetical projection onto t262's floor. This can
            # move both the camera and the image it will see. Do not retain a
            # spherical acquisition value for such a substitute.
            flattened = desired.copy()
            flattened[1] = init[1]
            restricted = closest_level_patch(flattened[[0,2]])
            if restricted["body_world_m"] is not None:
                reye = np.asarray(restricted["body_world_m"]) + mount
                restricted["camera_world_m"] = reye.tolist()
                restricted["camera_center_error_m"] = float(np.linalg.norm(reye-world))
            fs = np.asarray(finder.snap_point(flattened.astype(np.float32)),dtype=float)
            projection = None
            if np.isfinite(fs).all():
                plan = hs.ShortestPath()
                plan.requested_start, plan.requested_end = init.astype(np.float32),fs.astype(np.float32)
                valid_path = finder.find_path(plan) and np.isfinite(plan.geodesic_distance)
                same_floor_proj = bool(valid_path and
                     max(abs(float(pt[1]-init[1])) for pt in plan.points) <= .05)
                planar_correction = float(np.linalg.norm((flattened-fs)[[0,2]]))
                mounted = fs + mount
                c_err = float(np.linalg.norm(world-mounted))
                hq = h0 + round(hd/cfg["turn_deg"])*cfg["turn_deg"]
                pq = round(p/tilt)*tilt
                hr,pr=np.deg2rad([hq,pq])
                qlook=np.array([np.sin(hr)*np.cos(pr),np.sin(pr),-np.cos(hr)*np.cos(pr)])
                lookerr=float(np.rad2deg(np.arccos(np.clip(np.dot(qlook,direction),-1.,1.))))
                projection = dict(desired_horizontal_foot_on_current_floor=flattened.tolist(),
                        snapped_current_floor_body_m=fs.tolist(),same_floor_path=same_floor_proj,
                        same_floor_path_m=float(plan.geodesic_distance) if same_floor_proj else None,
                        horizontal_shift_from_requested_m=planar_correction,
                        reachable_at_same_xz_10cm=bool(same_floor_proj and planar_correction<=.10),
                        mounted_camera_world_m=mounted.tolist(),camera_center_error_m=c_err,
                        nearest_grid_world_heading_deg=float((hq+180)%360-180), nearest_grid_pitch_deg=float(pq),
                        nearest_grid_optical_direction_error_deg=lookerr,
                        satisfies_example_10cm_15deg=bool(same_floor_proj and c_err<=.10 and lookerr<=15))
            checks.append(dict(index=i, normalized_eye=eye.tolist(), desired_camera_world_m=world.tolist(),
                    desired_body_world_m=desired.tolist(), look_direction_world=direction.tolist(),
                    requested_world_heading_deg=h, requested_pitch_deg=p,
                    nearest_grid_yaw_error_deg=herr, nearest_grid_pitch_error_deg=perr,
                    navmesh_nearest_foot=foot.tolist() if finite else None,
                    closest_footplanar_error_m=planar_error, closest_footheight_error_m=height_error,
                    eye_y_minus_current_camera_y_m=float(world[1]-(init+mount)[1]),
                    eye_y_above_t262_ground_m=float(world[1]-init[1]), tested_floor_projection=projection,
                    constrained_same_floor_triangle_projection=restricted,
                    same_level_geodesic_m=path_m if same_level else None,
                    passes_necessary_samefloor_pose_conditions=necessary))
        result.update(eyes_source=origin_eyes,transform=transform,strict_sphere_checks=checks,
                      strict_pitch_yaw_tolerance_deg=.02,strict_foot_envelope_m=.001,
                      same_floor_path_delta_y_m=.05,
                      caution="A positive result checks necessary constraints only. Achieved pose requires a verified discrete actuation path. The spherical scan is not teleported.")
    save(args.out, result)
    print("Independent motion replay (15 suffixes): max world position error",
           max(r["independent_suffix_position_error_m"] for r in errs))
    if args.transform:
        print("Sphere passes necessary conditions", sum(r["passes_necessary_samefloor_pose_conditions"] for r in checks),"/",len(checks))
    engine.close()


if __name__ == "__main__":
    main()
