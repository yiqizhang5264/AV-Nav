"""Reconstruct six pre-action RGB and instance observations for each explicitly selected pilot UID."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import probe_action_geometry as geometry
import probe_habitat_motion as motion
from prepare_review_packets import six_steps


ACTION_TYPES = ["StopAction", "MoveForwardAction", "TurnLeftAction", "TurnRightAction", "LookUpAction", "LookDownAction"]
COMPARE_SIZE = (320, 240)
GATES = dict(endpoint_tolerance_m=0.01, min_image_fraction=0.75, max_mae=5.0,
             max_p95=15.0, min_wrong_frame_margin=2.0, near_duplicate_mae=2.0)
SIM_SOURCE = "https://github.com/facebookresearch/habitat-sim/blob/v0.2.5/src/esp/scene/HM3DSemanticScene.cpp"


def camera_and_actions(hs, flat):
    prefix = "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor."
    camera = {k[len(prefix):]: v for k, v in flat.items() if k.startswith(prefix)}
    if (camera["type"] != "HabitatSimRGBSensor" or camera["sensor_subtype"] != "PINHOLE"
            or camera["noise_model"] != "None" or camera["noise_model_kwargs"]):
        raise ValueError("Unsupported historical RGB sensor configuration")
    types = [v for k, v in flat.items() if re.fullmatch(r"habitat\.task\.actions\.[^.]+\.type", k)]
    if types != ACTION_TYPES:
        raise ValueError(f"Historical task action type order differs: {types}")
    specs = []
    for name, kind in (("rgb", hs.SensorType.COLOR), ("semantic", hs.SensorType.SEMANTIC)):
        spec = hs.CameraSensorSpec()
        spec.uuid, spec.sensor_type, spec.sensor_subtype = name, kind, hs.SensorSubType.PINHOLE
        spec.resolution = [camera["height"], camera["width"]]
        spec.position, spec.orientation, spec.hfov = camera["position"], camera["orientation"], camera["hfov"]
        specs.append(spec)
    tilt = {4: flat["habitat.task.actions.look_up.tilt_angle"], 5: -flat["habitat.task.actions.look_down.tilt_angle"]}
    return specs, camera, tilt


def archived_panel(cv, path, camera):
    composite = cv.imread(str(path))
    if composite is None:
        raise ValueError(f"Undecodable archived JPG {path}")
    h, w = composite.shape[:2]
    panel_w = int(camera["width"] * h / camera["height"])
    excluded = max(56, math.ceil(.06 * h))
    if w <= panel_w or h <= excluded:
        raise ValueError(f"Unexpected compositor dimensions {w} x {h}")
    panel = cv.cvtColor(composite[:, :panel_w], cv.COLOR_BGR2RGB)
    normalized = cv.resize(panel, COMPARE_SIZE, interpolation=cv.INTER_AREA)
    # Fixed mask derived solely from the original panel. Includes naturally saturated
    # surfaces. Dilation includes adjacent anti-aliasing and JPEG colour bleed.
    hi, lo = normalized.max(axis=2).astype(int), normalized.min(axis=2).astype(int)
    saturated = ((hi >= 175) & (lo <= 75) & (hi-lo >= 125)).astype(np.uint8)
    near_colour = cv.dilate(saturated, np.ones((5, 5), dtype=np.uint8)).astype(bool)
    first_row = math.ceil(excluded * COMPARE_SIZE[1] / h)
    non_title = np.indices(normalized.shape[:2])[0] >= first_row
    valid = non_title & ~near_colour
    return normalized, non_title, valid, dict(source=str(path), sha256=geometry.checksum(path),
        source_panel_size=[panel_w, h], excluded_source_top_rows=excluded,
        used_fraction_below_title=float(valid.sum() / non_title.sum()))


def errors(a, b, mask):
    if not np.any(mask):
        return dict(mae=None, p50=None, p90=None, p95=None, p99=None)
    difference = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(axis=2)[mask]
    return dict(mae=float(difference.mean()), **{f"p{q}": float(np.percentile(difference, q)) for q in (50, 90, 95, 99)})


def compare_window(cv, steps, originals, rendered):
    results = {}
    for step in steps:
        ref, non_title, valid, metadata = originals[step]
        shape = tuple(metadata["source_panel_size"])
        # Reproduce the first resize in both upstream itm_policy compositor branches.
        def resize(image):
            up = cv.resize(image, shape, interpolation=cv.INTER_LINEAR)
            return cv.resize(up, COMPARE_SIZE, interpolation=cv.INTER_AREA)
        rgb = {t: resize(rendered[t]) for t in steps}
        matches = {t: errors(ref, v, valid) for t, v in rgb.items()}
        own = matches[step]
        wrong = {t: score["mae"] for t, score in matches.items() if t != step}
        best_wrong = min((v for v in wrong.values() if v is not None), default=None)
        margin = None if own["mae"] is None or best_wrong is None else best_wrong-own["mae"]
        photo_ok = (own["mae"] is not None and own["mae"] <= GATES["max_mae"] and own["p95"] <= GATES["max_p95"]
                    and metadata["used_fraction_below_title"] >= GATES["min_image_fraction"])
        ambiguous = margin is None or margin < GATES["min_wrong_frame_margin"]
        historical_duplicates, replay_duplicates = [], []
        for t in wrong:
            other, _, other_valid, _ = originals[t]
            original_delta = errors(ref, other, valid & other_valid)["mae"]
            replay_delta = errors(rgb[step], rgb[t], non_title)["mae"]
            if original_delta is not None and original_delta <= GATES["near_duplicate_mae"]:
                historical_duplicates.append(t)
            if replay_delta is not None and replay_delta <= GATES["near_duplicate_mae"]:
                replay_duplicates.append(t)
        results[step] = dict(**metadata, masked_errors=own, unmasked_below_title=errors(ref, rgb[step], non_title),
                             wrong_step_mae=wrong, best_wrong_minus_own_mae=margin, absolute_match_passed=photo_ok,
                             wrong_step_indistinguishable=ambiguous, near_duplicate_archived_steps=historical_duplicates,
                             near_duplicate_replay_steps=replay_duplicates,
                             aligned=photo_ok and not ambiguous and not historical_duplicates and not replay_duplicates)
    return results


def semantic_table(path):
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        if "HM3D Semantic Annotations" not in f.readline():
            raise ValueError("Unexpected semantic table format")
        for row in csv.reader(f, skipinitialspace=True):
            if not row:
                continue
            raw_id, colour, category, region = row
            instance = int(raw_id)
            if instance in table:
                raise ValueError("Duplicate HM3D semantic table instance")
            table[instance] = dict(category=category, colour=colour, region=int(region))
    return table


def label_histogram(labels, size):
    if labels.shape != size or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Semantic observations must be integer instance labels aligned to RGB")
    values, counts = np.unique(labels, return_counts=True)
    return {int(v): int(n) for v, n in zip(values, counts)}


def q_wxyz(q):
    return [float(q.w), float(q.x), float(q.y), float(q.z)]


def observe(hs, engine, episode, actions, steps, views, tilt, *, retain_labels=None, retain_depth=None):
    import magnum as mn
    distance = geometry.distance_query(hs, engine.pathfinder, views)
    agent = engine.get_agent(0)
    initial = agent.get_state()
    initial.position, initial.rotation, initial.sensor_states = episode["start_position"], episode["start_rotation"], {}
    agent.set_state(initial, True)
    poses, renders, histograms, frames = [], {}, {}, {}
    for t, action in enumerate(actions):
        before = agent.get_state()
        poses.append(before.position.copy())
        if t in steps:
            obs = engine.get_sensor_observations()
            rgb = np.ascontiguousarray(obs["rgb"][:, :, :3])
            renders[t] = rgb.copy()
            histograms[t] = label_histogram(obs["semantic"], rgb.shape[:2])
            if retain_labels is not None:
                retain_labels[t] = obs["semantic"].copy()
            cam, sem = before.sensor_states["rgb"], before.sensor_states["semantic"]
            if (not np.allclose(cam.position, sem.position, atol=1e-6, rtol=0) or
                    abs(np.dot(q_wxyz(cam.rotation), q_wxyz(sem.rotation))) < 1.-1e-6):
                raise ValueError("RGB and semantic camera pose mismatch")
            if retain_depth is not None:
                depth_pose=before.sensor_states["depth"]
                if (not np.allclose(cam.position,depth_pose.position,atol=1e-6,rtol=0) or
                    abs(np.dot(q_wxyz(cam.rotation),q_wxyz(depth_pose.rotation)))<1.-1e-6):
                    raise ValueError("RGB and depth camera pose mismatch")
                retain_depth[t]=obs["depth"].copy()
            frames[t] = dict(step=t, action=action, pre_xyz=before.position.tolist(),
                             pre_distance_m=distance(before.position), body_rotation_wxyz=q_wxyz(before.rotation),
                             sensor_position=cam.position.tolist(), sensor_rotation_wxyz=q_wxyz(cam.rotation))
        if action in (1, 2, 3):
            agent.act(action)
        elif action in tilt:
            # Habitat-Lab 0.2.5 NavigationMovementAgentAction._move_camera_vertical.
            rotation = mn.Quaternion.rotation(mn.Deg(tilt[action]), mn.Vector3.x_axis())
            for sensor in agent._sensors.values():
                sensor.node.rotation = sensor.node.rotation * rotation
        elif action != 0 or t != len(actions)-1:
            raise ValueError(f"Unexpected action {action} at step {t}")
        if t in frames:
            post = agent.get_state().position
            frames[t].update(post_xyz=post.tolist(), post_distance_m=distance(post))
    poses.append(agent.get_state().position.copy())
    poses = np.asarray(poses)
    if not np.isfinite(poses).all() or not np.allclose(poses[0], episode["start_position"], atol=1e-5, rtol=0):
        raise ValueError("Invalid engine poses or start placement")
    return renders, histograms, frames, poses, distance


def endpoint(poses, distance, row, pilot):
    metrics = json.loads(row["metrics_json"])
    expected_post = float(metrics["distance_to_goal"])
    expected_pre = expected_post + float(metrics["distance_to_goal_reward"])
    if not (math.isclose(expected_post, float(pilot["terminal_env_distance_m"]), abs_tol=1e-8)
            and math.isclose(expected_pre, float(pilot["last_pre_env_distance_m"]), abs_tol=1e-8)):
        raise ValueError("Pilot/index endpoint references disagree")
    pre, post = distance(poses[-2]), distance(poses[-1])
    stairs = metrics.get("traveled_stairs")
    height_range = float(np.ptp(poses[:, 1]))
    stairs_agree = stairs in (0, 1) and bool(stairs) == (height_range > .9)
    delta = [None if x is None else x-y for x, y in ((pre, expected_pre), (post, expected_post))]
    return dict(pre_m=pre, post_m=post, logged_pre_m=expected_pre, logged_post_m=expected_post,
                pre_error_m=delta[0], post_error_m=delta[1], height_range_m=height_range, logged_stairs=stairs,
                computed_stairs=height_range > .9, stairs_agree=stairs_agree, start_m=distance(poses[0]),
                aligned=stairs_agree and all(d is not None and abs(d) <= GATES["endpoint_tolerance_m"] for d in delta))


def name_key(value):
    return " ".join(str(value).casefold().replace("_", " ").split())


def goal_mapping(scene, table, goals, target):
    objects = {}
    for obj in scene.objects:
        if obj is not None:
            objects.setdefault(int(obj.semantic_id), []).append(obj)
    records, seen = [], set()
    for goal in goals:
        sid = int(goal["object_id"])
        if sid in seen:
            raise ValueError(f"Duplicate dataset goal {sid}")
        seen.add(sid)
        annotated = table.get(sid)
        matches = objects.get(sid, [])
        obj = matches[0] if len(matches) == 1 else None
        raw = annotated["category"] if annotated else None
        sim_name = obj.category.name() if obj is not None and obj.category is not None else None
        obj_tag = str(obj.id) if obj is not None else None
        parts = re.fullmatch(r"(.*)_(\d+)", str(goal.get("object_name", "")))
        text_id = re.search(r"(?:^|_)(\d+)$", obj_tag or "")
        reasons = []
        if goal.get("object_category") not in (None, target):
            reasons.append("dataset_category_disagrees_with_goal_set")
        if not parts or int(parts[2]) != sid or name_key(parts[1]) != name_key(raw):
            reasons.append("dataset_object_name_disagrees_with_semantic_table")
        if sid <= 0 or not raw or len(matches) != 1 or name_key(raw) != name_key(sim_name):
            reasons.append("runtime_semantic_id_or_category_disagrees_with_table")
        if not text_id or int(text_id[1]) != sid:
            reasons.append("runtime_object_id_disagrees_with_semantic_id")
        records.append(dict(semantic_id=sid, dataset_object_name=goal.get("object_name"),
                            dataset_object_category=goal.get("object_category"), raw_category=raw,
                            runtime_object_id=obj_tag, runtime_category=sim_name,
                            viewpoints=len(goal.get("view_points", [])), reasons=reasons))
    return dict(aligned=bool(records) and all(not r["reasons"] for r in records), goals=records)


def historical_pixels(histogram, table, mapping, endpoint_ok, rgb_ok):
    # Empty or background-only semantic output cannot support absence of a target.
    known_pixels = sum(n for label, n in histogram.items() if label > 0 and label in table)
    if not (endpoint_ok and rgb_ok and mapping["aligned"] and known_pixels):
        return None
    total = sum(histogram.values())
    counts = {r["semantic_id"]: histogram.get(r["semantic_id"], 0) for r in mapping["goals"]}
    visible = sum(counts.values())
    return dict(instance_pixels=counts, target_pixels=visible, target_fraction=visible/total,
                total_pixels=total, known_instance_pixels=known_pixels)


def probe(hs, cv, row, pilot, gpu):
    for key in ("scene_id", "target_category", "stdout_path", "stdout_start_line", "stdout_stats_line"):
        if row[key] != pilot[key]:
            raise ValueError(f"Pilot/index mismatch on {key}")
    if Path(row["image_dir"]) != Path(pilot["original_image_dir"]):
        raise ValueError("Pilot/index image directory mismatch")
    log = Path(row["provenance_path"]).with_name("stderr.log")
    run = geometry.settings(log)
    flat, config_source = geometry.extract_config(log)
    episode, mesh, goal_key, groups, dataset_sha = geometry.episode_geometry(row, run)
    goals = geometry.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][goal_key]
    actions = geometry.read_actions(row)
    steps = six_steps(*(int(pilot[k]) for k in ("first_window_step", "center_step", "last_window_step")))
    if (len(actions) != int(pilot["policy_actions"]) or actions[-1] != int(pilot["final_action"])
            or steps[-1] >= len(actions)):
        raise ValueError("Recorded window or actions disagree with the pilot")
    specs, camera, tilt = camera_and_actions(hs, flat)
    original = {t: archived_panel(cv, Path(row["image_dir"]) / f"{t}.jpg", camera) for t in steps}
    cfg, _ = motion.create_config(hs, row, episode, mesh, run, flat)
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = True
    cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = gpu
    cfg.agents[0].sensor_specifications = specs
    cfg = hs.Configuration(cfg.sim_cfg, cfg.agents)
    table_path = mesh.with_name(mesh.name.replace(".basis.navmesh", ".semantic.txt"))
    table = semantic_table(table_path)
    engine = hs.Simulator(cfg)
    try:
        if not engine.pathfinder.is_loaded:
            raise ValueError("No active navigation mesh")
        mapping = goal_mapping(engine.semantic_scene, table, goals, row["target_category"])
        rgb, hist, frames, poses, distance = observe(hs, engine, episode, actions, steps,
                                                     np.concatenate([g[2] for g in groups]), tilt)
        end = endpoint(poses, distance, row, pilot)
    finally:
        engine.close()
    comparisons = compare_window(cv, steps, original, rgb)
    for t in steps:
        image = comparisons[t]
        frames[t].update(rgb=image, replay_label_histogram=hist[t],
                         historical_semantics=historical_pixels(hist[t], table, mapping,
                                                               end["aligned"], image["aligned"]))
    return dict(episode_uid=row["episode_uid"], goals_key=goal_key, target_category=row["target_category"],
                geometry=end, instance_mapping=mapping, frames=[frames[t] for t in steps], camera=camera,
                scene=cfg.sim_cfg.scene_id, scene_dataset_config=cfg.sim_cfg.scene_dataset_config_file,
                semantic_table=str(table_path), semantic_table_sha256=geometry.checksum(table_path),
                dataset_sha256=dataset_sha, episode_row_sha256=row["dataset_row_sha256"],
                actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(), config_source=config_source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "pilot", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--uid", action="append", required=True)
    parser.add_argument("--gpu-device", type=int, default=0)
    args = parser.parse_args()
    if len(set(args.uid)) != len(args.uid) or args.gpu_device < 0:
        parser.error("Specify distinct pilot UIDs and a nonnegative logical GPU index")
    import cv2
    import habitat_sim
    if getattr(habitat_sim, "__version__", "").split("+")[0] != "0.2.5":
        raise RuntimeError("This probe requires the historical Habitat-Sim 0.2.5")
    master, pilot = geometry.read_csv(args.index), geometry.read_csv(args.pilot)
    index = {r["episode_uid"]: r for r in master}
    subset = {r["episode_uid"]: r for r in pilot}
    if (len(index) != len(master) or len(subset) != len(pilot)
            or any(uid not in index or uid not in subset for uid in args.uid)):
        parser.error("Expected unique source rows and UIDs present in both the master index and pilot")
    args.out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (args.out/"windows.jsonl").open("x", encoding="utf-8") as stream:
        for uid in args.uid:
            try:
                result = probe(habitat_sim, cv2, index[uid], subset[uid], args.gpu_device)
                n = sum(f["historical_semantics"] is not None for f in result["frames"])
                counts.update(completed=1, sampled_frames=len(result["frames"]), released_frames=n)
                print(uid, n, "frames passed all gates", flush=True)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, AttributeError) as exc:
                result = dict(episode_uid=uid, error=f"{type(exc).__name__}: {exc}")
                counts.update(probe_failed=1)
                print(uid, result["error"], flush=True)
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
    paths = [args.index, args.pilot, Path(__file__), Path(motion.__file__), Path(geometry.__file__)]
    summary = dict(counts=dict(counts), gates=GATES, selected=args.uid, python=sys.executable,
                   habitat_sim_path=habitat_sim.__file__, habitat_sim_version=habitat_sim.__version__,
                   numpy_version=np.__version__, opencv_version=cv2.__version__, gpu_device=args.gpu_device,
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), semantic_mapping_source=SIM_SOURCE,
                   input_sha256={str(p): geometry.checksum(p) for p in paths})
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return int(counts["probe_failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
