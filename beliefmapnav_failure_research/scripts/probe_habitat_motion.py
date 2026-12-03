"""Replay issued body actions with Habitat-Sim controls, historical agent geometry and zero sensors."""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

import probe_action_geometry as geometry


NAV_FIELDS = ("agent_height", "agent_radius", "agent_max_climb", "agent_max_slope", "cell_size",
              "cell_height", "region_min_size", "region_merge_size", "edge_max_len", "edge_max_error",
              "verts_per_poly", "detail_sample_dist", "detail_sample_max_error", "filter_low_hanging_obstacles",
              "filter_ledge_spans", "filter_walkable_low_height_spans", "include_static_objects")


def describe_mesh_settings(settings):
    if settings is None:
        return None
    return {name: getattr(settings, name) for name in NAV_FIELDS if hasattr(settings, name)}


def create_config(hs, row, episode, archived_mesh, run, flat):
    prefix = "habitat.simulator."
    if flat[prefix + "default_agent_navmesh"] is not True:
        raise ValueError("Historical run did not request the default agent navmesh")
    physics = flat[prefix + "habitat_sim_v0.enable_physics"]
    if physics is not False:
        raise ValueError("This motion probe requires the observed physics-disabled configuration")
    cfg = hs.SimulatorConfiguration()
    cfg.create_renderer = False
    cfg.requires_textures = False
    cfg.enable_physics = physics
    cfg.allow_sliding = run["allow_sliding"]
    cfg.scene_id = str(archived_mesh.with_suffix(".glb"))
    dataset_config = episode.get("scene_dataset_config", "default")
    cfg.scene_dataset_config_file = (str(Path(row["source_root"]) / dataset_config)
                                     if dataset_config != "default" else "default")
    if not Path(cfg.scene_id).is_file() or (dataset_config != "default" and
                                           not Path(cfg.scene_dataset_config_file).is_file()):
        raise ValueError("Historical scene or per-episode scene dataset configuration is unavailable")
    agent = hs.AgentConfiguration()
    agent.height = flat[prefix + "agents.main_agent.height"]
    agent.radius = flat[prefix + "agents.main_agent.radius"]
    agent.sensor_specifications = []
    agent.action_space = {
        1: hs.ActionSpec("move_forward", hs.ActuationSpec(amount=run["forward_m"])),
        2: hs.ActionSpec("turn_left", hs.ActuationSpec(amount=run["turn_deg"])),
        3: hs.ActionSpec("turn_right", hs.ActuationSpec(amount=run["turn_deg"])),
    }
    requested = hs.nav.NavMeshSettings()
    requested.set_defaults()
    requested.agent_height = agent.height
    requested.agent_radius = agent.radius
    requested.include_static_objects = flat[prefix + "navmesh_include_static_objects"]
    cfg.navmesh_settings = requested
    return hs.Configuration(cfg, [agent]), requested


def run_motion(engine, episode, actions):
    agent = engine.get_agent(0)
    initial = agent.get_state()
    initial.position = episode["start_position"]
    initial.rotation = episode["start_rotation"]
    initial.sensor_states = {}
    agent.set_state(initial, True)
    poses = [agent.get_state().position.copy()]
    for action in actions:
        # Historical STOP terminates without translation. LOOK actions only tilt sensors.
        if action in (1, 2, 3):
            agent.act(action)
        poses.append(agent.get_state().position.copy())
    poses = np.asarray(poses, dtype=np.float32)
    if not np.isfinite(poses).all() or not np.allclose(poses[0], episode["start_position"], atol=1e-5, rtol=0):
        raise ValueError("Invalid initial placement or nonfinite engine position")
    return poses


def probe(hs, row, pilot, tolerance):
    for key in ("scene_id", "target_category", "stdout_path", "stdout_start_line", "stdout_stats_line"):
        if row[key] != pilot[key]:
            raise ValueError(f"Pilot/index mismatch on {key}")
    stderr = Path(row["provenance_path"]).with_name("stderr.log")
    run = geometry.settings(stderr)
    flat, _ = geometry.extract_config(stderr)
    episode, mesh, goals_key, groups, dataset_sha = geometry.episode_geometry(row, run)
    actions = geometry.read_actions(row)
    center = int(pilot["center_step"])
    if (len(actions) != int(pilot["policy_actions"]) or actions[-1] != int(pilot["final_action"])
            or not 0 <= center < len(actions)):
        raise ValueError("Pilot action count, final action or center inconsistent")
    cfg, requested = create_config(hs, row, episode, mesh, run, flat)
    engine = hs.Simulator(cfg)
    try:
        if engine.config.sim_cfg.create_renderer or engine.config.sim_cfg.requires_textures or not engine.pathfinder.is_loaded:
            raise ValueError("Expected a loaded CPU navigation mesh with rendering and textures disabled")
        poses = run_motion(engine, episode, actions)
        distance = geometry.distance_query(hs, engine.pathfinder, np.concatenate([v for _, _, v in groups]))
        d = [distance(p) for p in poses]
        candidates = []
        for ordinal, object_id, views in groups:
            dist = geometry.distance_query(hs, engine.pathfinder, views)(poses[center])
            if dist is not None:
                candidates.append(dict(ordinal=ordinal, object_id=object_id, distance_m=dist,
                                       viewpoint_y_range_m=[float(views[:, 1].min()), float(views[:, 1].max())]))
        effective_settings = describe_mesh_settings(getattr(engine.pathfinder, "nav_mesh_settings", None))
        navigable_area = float(engine.pathfinder.navigable_area)
    finally:
        engine.close()

    metrics = json.loads(row["metrics_json"])
    post = float(metrics["distance_to_goal"])
    pre = post + float(metrics["distance_to_goal_reward"])
    if not (math.isclose(pre, float(pilot["last_pre_env_distance_m"]), abs_tol=1e-8) and
            math.isclose(post, float(pilot["terminal_env_distance_m"]), abs_tol=1e-8)):
        raise ValueError("Pilot endpoint references disagree with master metrics")
    pre_error = None if d[-2] is None else d[-2] - pre
    post_error = None if d[-1] is None else d[-1] - post
    height_range = float(np.ptp(poses[:, 1]))
    stairs = metrics.get("traveled_stairs")
    if stairs is not None and stairs not in (0, 1):
        raise ValueError("Invalid traveled_stairs reference")
    stairs_agree = None if stairs is None else bool(stairs) == (height_range > 0.9)
    aligned = (all(e is not None and abs(e) <= tolerance for e in [pre_error, post_error]) and stairs_agree is not False)
    return dict(episode_uid=row["episode_uid"], alignment="endpoint_checks_passed" if aligned else "unaligned",
                goals_key=goals_key, dataset_sha256=dataset_sha, episode_row_sha256=row["dataset_row_sha256"],
                scene=cfg.sim_cfg.scene_id, scene_dataset_config=cfg.sim_cfg.scene_dataset_config_file,
                requested_navmesh_settings=describe_mesh_settings(requested), effective_navmesh_settings=effective_settings,
                navigable_area_m2=navigable_area, run_config=run, renderer=False, sensor_count=0, physics=False,
                action_count=len(actions), actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
                start_dataset_xyz_m=episode["start_position"], start_dataset_rotation_xyzw=episode["start_rotation"],
                start_y_m=float(poses[0, 1]), start_info_distance_m=float(row["initial_geodesic_distance"]),
                start_geometry_viewpoint_distance_m=d[0], engine_pre_xyz_m=poses[-2].tolist(), engine_post_xyz_m=poses[-1].tolist(),
                logged_pre_distance_m=pre, estimated_pre_distance_m=d[-2], pre_error_m=pre_error,
                logged_post_distance_m=post, estimated_post_distance_m=d[-1], post_error_m=post_error,
                logged_traveled_stairs=stairs, geometry_height_range_m=height_range, geometry_traveled_stairs=height_range > 0.9,
                stairs_agree=stairs_agree, center_step=center, center_estimated_agent_y_m=float(poses[center, 1]),
                center_estimated_xyz_m=poses[center].tolist(), center_estimated_distance_m=d[center],
                center_nearest_estimated_instance=min(candidates, key=lambda v: v["distance_m"], default=None),
                center_estimated_instances_within_1m=[v for v in candidates if v["distance_m"] <= 1.],
                geometry_estimate_pre_action_steps_within_1m=[i for i, v in enumerate(d[:-1]) if v is not None and v <= 1.],
                pre_action_steps_without_geodesic=sum(v is None for v in d[:-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "pilot", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--uid", help="Replay only this audited pilot episode")
    parser.add_argument("--tolerance-m", type=float, default=0.01)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance_m) or args.tolerance_m < 0:
        parser.error("Expected finite, nonnegative endpoint tolerance")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import habitat_sim

    master = geometry.read_csv(args.index)
    index = {row["episode_uid"]: row for row in master}
    selected = [row for row in geometry.read_csv(args.pilot) if args.uid is None or row["episode_uid"] == args.uid]
    if len(master) != len(index) or not selected or len({r["episode_uid"] for r in selected}) != len(selected):
        raise ValueError("Expected unique audited episode IDs and at least one pilot match")
    args.out.mkdir(parents=True, exist_ok=False)
    counts = dict(endpoint_checks_passed=0, unaligned=0, probe_failed=0)
    with (args.out / "geometry.jsonl").open("x", encoding="utf-8") as stream:
        for row in selected:
            uid = row["episode_uid"]
            try:
                result = probe(habitat_sim, index[uid], row, args.tolerance_m)
            except (OSError, KeyError, ValueError, IndexError, RuntimeError, AttributeError, TypeError) as exc:
                result = dict(episode_uid=uid, alignment="probe_failed", error=f"{type(exc).__name__}: {exc}")
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            print(uid, result["alignment"], result.get("error", ""), flush=True)
            counts[result["alignment"]] += 1
    inputs = [args.index, args.pilot, Path(__file__), Path(geometry.__file__)]
    summary = dict(scope="Zero-sensor Habitat-Sim agent motion. Endpoint agreement checks do not identify historical "
                         "intermediate poses, target instances or visibility. All 1 m candidates are geometric estimates.",
                   tolerance_m=args.tolerance_m, uid=args.uid, counts=counts, python=sys.executable, numpy_version=np.__version__,
                   habitat_sim_version=getattr(habitat_sim, "__version__", None), habitat_sim_path=habitat_sim.__file__,
                   input_sha256={str(p): geometry.checksum(p) for p in inputs})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return int(counts["probe_failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
