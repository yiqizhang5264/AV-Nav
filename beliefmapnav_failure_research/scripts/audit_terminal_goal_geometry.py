"""Bound the last internal XY goal against annotated centers and legal viewpoints on a fixed sample."""

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from build_episode_index import checksum
import probe_action_geometry as geo
import replay_full_opportunities as replay


BRANCHES = ("navigate_xy_at_most_0.6", "navigate_xy_change_below_0.1")
LABELS = ("false_positive", "bad_stop_true_positive")
SEED = "bmnav-terminal-geometry-v1"


def order(uid):
    return hashlib.sha256(f"{SEED}|{uid}".encode()).hexdigest()


def select(master, terminals):
    pairs = []
    for branch, label in itertools.product(BRANCHES, LABELS):
        cases = [u for u, t in terminals.items() if t["original_success"] == "0"
                 and t["L2_terminal_branch"] == branch and t["logger"] == label]
        for uid in sorted(cases, key=order)[:2]:
            row = master[uid]
            controls = [u for u, t in terminals.items() if t["original_success"] == "1"
                        and t["L2_terminal_branch"] == branch and master[u]["scene_id"] == row["scene_id"]
                        and master[u]["target_category"] == row["target_category"]]

            def key(u):
                return (master[u]["stdout_path"] != row["stdout_path"],
                        abs(float(master[u]["initial_geodesic_distance"]) - float(row["initial_geodesic_distance"])),
                        order(u))

            control = min(controls, key=key, default=None)
            pairs.append(dict(branch=branch, original_label=label, eligible_failure_n=len(cases), failure=uid,
                              control=control, control_pool_n=len(controls),
                              same_attempt=master[control]["stdout_path"] == row["stdout_path"] if control else None,
                              initial_distance_gap_m=key(control)[1] if control else None))
    return pairs


def read_polar_records(terminals):
    """XY distance and bearing are printed on adjacent lines in the navigate branch."""
    by_log = defaultdict(dict)
    for uid, r in terminals.items():
        xy_lf = int(r["branch_evidence_lf"])
        for line, prefix in [(xy_lf - 1, b"origin theta:"), (xy_lf, b"cur_dis_to_goal:")]:
            requests = by_log[r["stdout_path"]]
            if line in requests:
                raise ValueError("Overlapping scalar records")
            requests[line] = (uid, prefix)
    observations = defaultdict(dict)
    for path, requests in by_log.items():
        with Path(path).open("rb") as stream:
            for lf, raw in enumerate(itertools.islice(stream, max(requests)), 1):
                if lf not in requests:
                    continue
                uid, prefix = requests[lf]
                raw = raw.strip()
                if not raw.startswith(prefix):
                    raise ValueError(f"Unexpected source text at {path} line {lf}")
                value = float(raw[len(prefix):])
                if not math.isfinite(value):
                    raise ValueError("Nonfinite policy scalar")
                observations[uid]["theta" if prefix.startswith(b"origin") else "rho"] = value
    for uid, t in terminals.items():
        if observations[uid].keys() != {"theta", "rho"} or observations[uid]["rho"] != float(t["policy_xy_m"]):
            raise ValueError(f"Failed to recover terminal pose evidence for {uid}")
    return observations


def implied_aim_xz(position, yaw, rho, theta):
    # Habitat's local front is -Z and left is -X. Positive yaw rotates front toward left.
    forward = np.array([-math.sin(yaw), -math.cos(yaw)])
    left = np.array([-math.cos(yaw), math.sin(yaw)])
    return position[[0, 2]] + rho * (math.cos(theta)*forward + math.sin(theta)*left)


def spatial_summary(position, aim, rho, coords, instance_ids):
    if not len(coords):
        return None
    xyz = np.asarray(coords, dtype=np.float64)
    if xyz.shape != (len(instance_ids), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid annotated locations")
    body_dist = np.linalg.norm(xyz[:, [0, 2]] - position[[0, 2]], axis=1)
    aim_dist = np.linalg.norm(xyz[:, [0, 2]] - aim, axis=1)
    ib, ia = int(body_dist.argmin()), int(aim_dist.argmin())
    lo, hi = float(np.min(np.abs(body_dist-rho))), float(body_dist[ib]+rho)
    if not lo - 1e-7 <= aim_dist[ia] <= hi + 1e-7:
        raise ValueError("Reconstructed aim violates a yaw-independent triangle bound")
    return dict(n=len(xyz), body_nearest_xz_m=float(body_dist[ib]), aim_nearest_xz_lower_bound_m=lo,
                aim_nearest_xz_upper_bound_m=hi, aim_nearest_xz_m=float(aim_dist[ia]),
                nearest_to_aim_object_id=instance_ids[ia], nearest_to_aim_xyz=xyz[ia].tolist(),
                nearest_to_aim_height_minus_body_m=float(xyz[ia, 1] - position[1]),
                minimum_absolute_height_difference_m=float(np.abs(xyz[:, 1] - position[1]).min()))


def details(hs, engines, row, t, historical, polar, steps):
    uid = row["episode_uid"]
    actions = [a for _, a, _ in steps]
    if (historical["status"] != "aligned" or steps[-1] != ("navigate", 0, int(t["action_lf"]))
            or len(actions) != int(t["last_step"])+1 or historical["actions_sha256"] != hashlib.sha256(bytes(actions)).hexdigest()):
        raise ValueError(f"Mismatched STOP/action sequence for {uid}")
    run, flat, source = replay.run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep, mesh, key, groups, digest = geo.episode_geometry(row, run)
    if digest != historical["dataset_sha256"] or historical["config_sha256"] != source["extracted_block_sha256"]:
        raise ValueError(f"Changed dataset or run configuration for {uid}")
    dataset, _ = geo.load_dataset(Path(row["dataset_file"]))
    instances = dataset["goals_by_category"][key]
    engine = engines.get(row, ep, mesh, run, flat, source["extracted_block_sha256"])
    if max(replay.check_start(engine, ep)) > 1e-5:
        raise ValueError("Start pose mismatch")
    all_views = np.concatenate([v for _, _, v in groups])
    poses, distances = replay.measure_motion(hs, engine, actions, all_views)
    trace_error = float(np.max(np.abs(np.asarray(historical["cached_distance_trace_m"]) - distances)))
    if (trace_error >= 1e-4 or not np.array_equal(poses[-1], poses[-2]) or not math.isfinite(trace_error)
            or abs(distances[-2]-float(t["terminal_pre_viewpoint_m"])) >= 1e-4):
        raise ValueError(f"Unaligned native geometry for {uid}")
    position = poses[-2].astype(np.float64)
    rotation = engine.get_agent(0).get_state().rotation
    if abs(rotation.x) + abs(rotation.z) > 1e-5:
        raise ValueError("Expected planar body orientation")
    yaw = 2*math.atan2(rotation.y, rotation.w)
    aim = implied_aim_xz(position, yaw, polar["rho"], polar["theta"])
    center_ids, centers, missing, center_to_view = [], [], [], []
    view_ids = []
    for ordinal, obj_id, views in groups:
        view_ids.extend([obj_id]*len(views))
        center = instances[ordinal].get("position")
        if center is None:
            missing.append(obj_id)
            continue
        center = np.asarray(center, dtype=float)
        centers.append(center)
        center_ids.append(obj_id)
        center_to_view.append(float(np.linalg.norm(views[:, [0, 2]] - center[[0, 2]], axis=1).min()))
    center_result = spatial_summary(position, aim, polar["rho"], centers, center_ids) if not missing else None
    return dict(episode_uid=uid, branch=t["L2_terminal_branch"], original_label=t["logger"],
                scene=row["scene_id"], target=row["target_category"], mode="navigate", final_action=0,
                policy_step=int(t["last_step"]), action_lf=int(t["action_lf"]), xy_lf=int(t["branch_evidence_lf"]),
                theta_lf=int(t["branch_evidence_lf"])-1, stdout_path=row["stdout_path"],
                body_xyz=position.tolist(), yaw_rad=yaw, policy_rho_m=polar["rho"], policy_theta_rad=polar["theta"],
                implied_policy_aim_xz=aim.tolist(), annotated_centers_with_legal_views=center_result,
                missing_center_object_ids=missing, unique_center_count=len(set(map(tuple, centers))),
                annotated_instance_count=len(instances), instances_with_legal_viewpoints=len(groups),
                largest_center_to_own_nearest_view_xz_m=max(center_to_view, default=None),
                legal_viewpoints=spatial_summary(position, aim, polar["rho"], all_views, view_ids),
                body_native_geodesic_to_legal_viewpoints_m=distances[-2], native_trace_max_error_m=trace_error)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("index", "terminal", "native", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    import habitat_sim as hs
    rows = geo.read_csv(a.index)
    terminal_rows = geo.read_csv(a.terminal)
    master = {r["episode_uid"]: r for r in rows}
    terminals = {r["episode_uid"]: r for r in terminal_rows}
    if len(master) != len(rows) or len(terminals) != len(terminal_rows) or master.keys() != terminals.keys():
        raise ValueError("Invalid cohort identity")
    pairs = select(master, terminals)
    uids = {u for pair in pairs for u in (pair["failure"], pair["control"]) if u}
    polar = read_polar_records({u: terminals[u] for u in uids})
    with a.native.open(encoding="utf-8") as src:
        historical = {r["episode_uid"]: r for r in map(json.loads, src) if r["episode_uid"] in uids}
    engines = replay.EngineCache(hs)
    results = []
    try:
        for row, steps, err in replay.grouped_steps([master[u] for u in sorted(uids)]):
            if err:
                raise ValueError(err)
            u = row["episode_uid"]
            results.append(details(hs, engines, row, terminals[u], historical[u], polar[u], steps))
    finally:
        engines.close()
    output = dict(seed=SEED, sample="Two SHA256-ordered failures per nonempty 2x2 stratum. Controls matched with replacement.",
                  coordinate_frame="world XZ meters, body and legal viewpoints are base positions, centers are dataset point annotations",
                  inference="Bounds are distances to annotated points, not object surfaces. Viewpoint height differences are descriptive.",
                  pairs=pairs, episodes=results, sha256={str(f): checksum(f) for f in (a.index, a.terminal, a.native, Path(__file__))})
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out/"terminal_geometry.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Validated {len(pairs)} failure pairs and {len(results)} unique CPU terminal positions.")


if __name__ == "__main__":
    main()
