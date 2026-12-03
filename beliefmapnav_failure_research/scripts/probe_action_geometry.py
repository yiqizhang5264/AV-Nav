"""Estimate ObjectNav action geometry on archived navmeshes with CPU PathFinder only."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from build_episode_index import checksum, jdump
from runtime_summary import extract_config


STEP = re.compile(rb"Step: (\d+) \| Mode: [\w-]+ \| Action: ([0-5])")
DEFAULT_SCENE_PREFIX = "data/scene_datasets/"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=None)
def settings(stderr):
    cfg, source = extract_config(stderr)
    forward = cfg["habitat.simulator.forward_step_size"]
    turn = cfg["habitat.simulator.turn_angle"]
    sliding = cfg["habitat.simulator.habitat_sim_v0.allow_sliding"]
    if forward != 0.25 or turn != 30 or type(sliding) is not bool:
        raise ValueError(f"Unexpected forward step, turn angle or sliding setting in {stderr}")
    if cfg["habitat.task.measurements.distance_to_goal.distance_to"] != "VIEW_POINTS":
        raise ValueError(f"Expected VIEW_POINTS metric in {stderr}")
    mesh_options = {k: v for k, v in cfg.items()
                    if k.endswith((".default_agent_navmesh", ".navmesh_include_static_objects"))}
    return dict(forward_m=forward, turn_deg=turn, allow_sliding=sliding,
                scenes_dir=cfg["habitat.dataset.scenes_dir"], mesh_options=mesh_options, config=source)


def read_actions(row):
    start, end = int(row["stdout_start_line"]), int(row["stdout_stats_line"])
    actions = []
    number = 0
    with Path(row["stdout_path"]).open("rb") as stream:
        for number, raw in enumerate(itertools.islice(stream, start-1, end), start):
            line = raw.strip()
            if number == end and not line.startswith(b"episode_stats:"):
                raise ValueError(f"Missing endpoint at line {end}")
            if line.startswith(b"Step:"):
                match = STEP.fullmatch(line)
                if not match or int(match[1]) != len(actions):
                    raise ValueError(f"Invalid action or step at stdout line {number}")
                actions.append(int(match[2]))
    if not actions or len(actions) != int(row["action_print_count"]) or number != end:
        raise ValueError("Incomplete episode action sequence")
    return actions


@lru_cache(maxsize=1)
def load_dataset(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream), checksum(path)


def episode_geometry(row, config):
    dataset, digest = load_dataset(Path(row["dataset_file"]))
    episode = dataset["episodes"][int(row["episode_id"])]
    if hashlib.sha256(jdump(episode).encode()).hexdigest() != row["dataset_row_sha256"]:
        raise ValueError("Dataset episode hash disagrees with audited index")
    raw_scene, category = episode["scene_id"], episode["object_category"]
    if raw_scene != row["dataset_scene_path"] or category != row["target_category"]:
        raise ValueError("Indexed scene or raw category disagrees with dataset")
    scene_path = raw_scene[len(DEFAULT_SCENE_PREFIX):] if raw_scene.startswith(DEFAULT_SCENE_PREFIX) else raw_scene
    mesh = (Path(row["source_root"]) / config["scenes_dir"] / scene_path).with_suffix(".navmesh")
    if not mesh.name.endswith(".basis.navmesh"):
        raise ValueError(f"Unexpected archived HM3D basis navmesh filename {mesh}")
    key = f"{Path(raw_scene).name}_{category}"
    instances = dataset["goals_by_category"][key]
    groups = []
    for ordinal, instance in enumerate(instances):
        views = [vp["agent_state"]["position"] for vp in instance["view_points"]]
        if views:
            group = np.asarray(views, dtype=np.float32)
            if group.ndim != 2 or group.shape[1] != 3 or not np.isfinite(group).all():
                raise ValueError(f"Invalid viewpoints at {key} instance {ordinal}")
            groups.append((ordinal, instance.get("object_id"), group))
    if not groups:
        raise ValueError(f"Missing viewpoints for {key}")
    return episode, mesh, key, groups, digest


def positions(finder, config, episode, actions):
    x, y, z, w = episode["start_rotation"]
    if abs(x) > 1e-5 or abs(z) > 1e-5 or abs(y*y + w*w - 1.) > 1e-5:
        raise ValueError("Start rotation is not a unit planar xyzw quaternion")
    yaw = 2 * math.atan2(y, w)
    angle = math.radians(config["turn_deg"])
    step = finder.try_step if config["allow_sliding"] else finder.try_step_no_sliding
    pos = np.asarray(episode["start_position"], dtype=np.float32)
    result = [pos]
    for action in actions:
        if action == 1:
            direction = np.array([-math.sin(yaw), 0., -math.cos(yaw)], dtype=np.float32)
            pos = np.asarray(step(pos, pos + config["forward_m"] * direction), dtype=np.float32)
            if pos.shape != (3,) or not np.isfinite(pos).all():
                raise ValueError("PathFinder returned an invalid step")
        elif action == 2:
            yaw += angle
        elif action == 3:
            yaw -= angle
        # STOP and camera tilt preserve agent-body position and yaw.
        result.append(pos)
    return np.asarray(result)


def distance_query(sim, finder, viewpoints):
    request = sim.MultiGoalShortestPath()
    request.requested_ends = viewpoints
    cache = {}

    def distance(pos):
        key = pos.tobytes()
        if key not in cache:
            request.requested_start = pos
            found = finder.find_path(request)
            value = float(request.geodesic_distance) if found else math.inf
            cache[key] = value if math.isfinite(value) else None
        return cache[key]

    return distance


@lru_cache(maxsize=1)
def archived_mesh(sim, path):
    finder = sim.PathFinder()
    if not path.is_file() or not finder.load_nav_mesh(str(path)):
        raise ValueError(f"Could not load archived navmesh {path}")
    return finder, checksum(path)


def reconstruct(sim, row, pilot, tolerance):
    for key in ("scene_id", "target_category", "stdout_path", "stdout_start_line", "stdout_stats_line"):
        if row[key] != pilot[key]:
            raise ValueError(f"Pilot/index mismatch on {key}")
    config = settings(Path(row["provenance_path"]).with_name("stderr.log"))
    episode, mesh, goals_key, groups, dataset_sha = episode_geometry(row, config)
    finder, mesh_sha = archived_mesh(sim, mesh)
    actions = read_actions(row)
    center = int(pilot["center_step"])
    if (len(actions) != int(pilot["policy_actions"]) or actions[-1] != int(pilot["final_action"])
            or not 0 <= center < len(actions)):
        raise ValueError("Pilot action count, final action or center inconsistent")
    trajectory = positions(finder, config, episode, actions)
    all_views = np.concatenate([group for _, _, group in groups])
    distance = distance_query(sim, finder, all_views)
    d = [distance(pos) for pos in trajectory]
    metrics = json.loads(row["metrics_json"])
    post = float(metrics["distance_to_goal"])
    pre = post + float(metrics["distance_to_goal_reward"])
    if not (math.isclose(post, float(pilot["terminal_env_distance_m"]), abs_tol=1e-8) and
            math.isclose(pre, float(pilot["last_pre_env_distance_m"]), abs_tol=1e-8)):
        raise ValueError("Pilot logged distance references disagree with master metrics")
    pre_error = None if d[-2] is None else d[-2] - pre
    post_error = None if d[-1] is None else d[-1] - post
    height_range = float(np.ptp(trajectory[:, 1]))
    stairs = metrics.get("traveled_stairs")
    if stairs is not None and stairs not in (0, 1):
        raise ValueError("Unexpected traveled_stairs value")
    stairs_agree = None if stairs is None else (height_range > 0.9) == bool(stairs)
    aligned = (all(v is not None and abs(v) <= tolerance for v in (pre_error, post_error))
               and stairs_agree is not False)
    candidates = []
    for ordinal, object_id, views in groups:
        dist = distance_query(sim, finder, views)(trajectory[center])
        if dist is not None:
            candidates.append(dict(ordinal=ordinal, object_id=object_id, distance_m=dist,
                                   viewpoint_y_range_m=[float(min(views[:, 1])), float(max(views[:, 1]))]))
    nearest = min(candidates, key=lambda r: r["distance_m"], default=None)
    return dict(episode_uid=row["episode_uid"], alignment="endpoint_checks_passed" if aligned else "unaligned",
                episode_row_sha256=row["dataset_row_sha256"], dataset_path=row["dataset_file"], dataset_sha256=dataset_sha,
                mesh_path=str(mesh), mesh_sha256=mesh_sha, goals_key=goals_key,
                instances_with_viewpoints=len(groups), total_viewpoints=len(all_views), run_config=config,
                stdout_path=row["stdout_path"], stdout_line_range=[int(row["stdout_start_line"]), int(row["stdout_stats_line"])],
                action_count=len(actions), actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(),
                start_dataset_xyz_m=episode["start_position"], start_y_m=episode["start_position"][1],
                start_dataset_rotation_xyzw=episode["start_rotation"],
                start_info_distance_m=float(row["initial_geodesic_distance"]), start_geometry_viewpoint_distance_m=d[0],
                logged_pre_distance_m=pre, estimated_pre_distance_m=d[-2], pre_error_m=pre_error,
                logged_post_distance_m=post, estimated_post_distance_m=d[-1], post_error_m=post_error,
                logged_traveled_stairs=stairs, geometry_height_range_m=height_range, stairs_agree=stairs_agree,
                geometry_traveled_stairs=height_range > 0.9, center_step=center,
                center_estimated_agent_y_m=float(trajectory[center, 1]), center_estimated_distance_m=d[center],
                center_nearest_estimated_instance=nearest,
                center_estimated_instances_within_1m=[r for r in candidates if r["distance_m"] <= 1.0],
                geometry_estimate_pre_action_steps_within_1m=[i for i, value in enumerate(d[:-1])
                                                            if value is not None and value <= 1.0],
                pre_action_steps_without_geodesic=sum(value is None for value in d[:-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "pilot", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tolerance-m", type=float, default=0.01)
    args = parser.parse_args()
    if not math.isfinite(args.tolerance_m) or args.tolerance_m < 0:
        parser.error("Expected a finite nonnegative endpoint tolerance")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import habitat_sim

    master = read_csv(args.index)
    index = {row["episode_uid"]: row for row in master}
    pilot = read_csv(args.pilot)
    if not pilot or len(index) != len(master) or len({r["episode_uid"] for r in pilot}) != len(pilot):
        raise ValueError("Expected unique audited episode IDs and a nonempty pilot")
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    with (args.out / "geometry.jsonl").open("x", encoding="utf-8") as stream:
        for selected in pilot:
            uid = selected["episode_uid"]
            try:
                result = reconstruct(habitat_sim, index[uid], selected, args.tolerance_m)
            except (ValueError, OSError, KeyError, IndexError, RuntimeError) as exc:
                result = dict(episode_uid=uid, alignment="probe_failed", error=f"{type(exc).__name__}: {exc}")
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            print(uid, result["alignment"], flush=True)
            results.append(result)
    summary = dict(scope="Offline geometry estimates on archived navmeshes. Intermediate poses, instances, and "
                         "1 m candidates are estimates even when endpoint checks pass. The info start distance "
                         "can have a different endpoint definition and is reported separately.",
                   state_numbering="state i precedes action i; final state follows the last action",
                   tolerance_m=args.tolerance_m, python=sys.executable, habitat_sim_path=habitat_sim.__file__,
                   habitat_sim_version=getattr(habitat_sim, "__version__", None), numpy_version=np.__version__,
                   input_sha256={str(p): checksum(p) for p in [args.index, args.pilot, Path(__file__)]},
                   counts={status: sum(r["alignment"] == status for r in results)
                           for status in ("endpoint_checks_passed", "unaligned", "probe_failed")})
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return int(any(r["alignment"] == "probe_failed" for r in results))


if __name__ == "__main__":
    sys.exit(main())
