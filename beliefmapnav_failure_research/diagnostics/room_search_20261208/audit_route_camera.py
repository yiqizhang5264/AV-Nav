"""Independently replay the actions actually applied by a frontier-trial worker."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import habitat_sim as hs
import numpy as np


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def policy_xy(episode, position):
    _, qy, _, qw = episode["start_rotation"]
    yaw = 2 * math.atan2(qy, qw)
    dx, _, dz = position - np.asarray(episode["start_position"])
    return np.array([-math.sin(yaw)*dx - math.cos(yaw)*dz,
                     -math.cos(yaw)*dx + math.sin(yaw)*dz])


def audit(root, arm, limit):
    sys.path.insert(0, str(root / "scripts"))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start, run_config
    from restore_native_sensor_snapshot import apply

    with (arm / "fork.jsonl").open() as stream:
        rows = [json.loads(s) for s in stream if s.endswith("\n")]
    if rows[0]["event"] != "header":
        raise ValueError("Missing fork identity")
    uid, gate = rows[0]["uid"], rows[0]["gate"]
    all_actions = [r for r in rows if r["event"] == "action"]
    if limit is None:
        if rows[-1].get("status") != "natural_terminal":
            raise ValueError("Full action replay requires a completed run")
        actions = all_actions
    else:
        actions = all_actions[:limit]
        if len(actions) != limit:
            raise ValueError("Requested calibration prefix is incomplete")
    if [r["t"] for r in actions] != list(range(len(actions))):
        raise ValueError("Action time base differs")
    row, = [r for r in geo.read_csv(root / "data/episode_master_index.csv") if r["episode_uid"] == uid]
    run, flat, cfg_info = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep, mesh, key, groups, data_sha = geo.episode_geometry(row, run)
    goals = [x for x in geo.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][key]
             if x["view_points"]]
    sensors, camera, tilt = sem.camera_and_actions(hs, flat)
    cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = 0
    cfg.agents[0].sensor_specifications = sensors
    table = sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh", ".semantic.txt")))
    eng = hs.Simulator(hs.Configuration(cfg.sim_cfg, cfg.agents))
    try:
        if max(check_start(eng, ep)) > 1e-5:
            raise ValueError("Start state mismatch")
        mapping = sem.goal_mapping(eng.semantic_scene, table, goals, row["target_category"])
        if not mapping["aligned"]:
            raise ValueError("Semantic instance IDs not verified")
        ids = [g["semantic_id"] for g in mapping["goals"]]
        distance = geo.distance_query(hs, eng.pathfinder, np.concatenate([g[2] for g in groups]))
        agent = eng.get_agent(0)
        def at_state():
            return np.array(agent.get_state().position, dtype=np.float64)
        jpg = {int(p.stem): p for p in (arm / "merge_images").glob("*/*.jpg") if p.stem.isdigit()}
        out, total_travel, branch_travel = [], 0., 0.
        for r in actions:
            t = r["t"]
            pos = at_state()
            item = dict(t=t, mode=r["mode"], action=r["applied"],
                        xy_error_m=float(np.linalg.norm(policy_xy(ep, pos) - r["robot_xy"])))
            if t >= gate or limit is not None or t in jpg:
                obs = eng.get_sensor_observations()
                rgb = np.ascontiguousarray(obs["rgb"][:, :, :3])
                rgb_pose, label_pose = (agent.get_state().sensor_states[k] for k in ["rgb","semantic"])
                if np.linalg.norm(rgb_pose.position-label_pose.position) > 1e-5 or abs(
                        np.dot(sem.q_wxyz(rgb_pose.rotation), sem.q_wxyz(label_pose.rotation))) < 1.-1e-6:
                    raise ValueError("Semantic and RGB camera disagreement")
                pix = {i: int(np.count_nonzero(obs["semantic"] == i)) for i in ids}
                item.update(rgb_exact=sha(rgb)==r["rgb_sha256"], legal_instance_pixels=pix,
                            legal_m=distance(pos))
                if t in jpg:
                    orig, _, valid, _ = sem.archived_panel(cv2, jpg[t], camera)
                    rendered = cv2.resize(rgb, sem.COMPARE_SIZE, interpolation=cv2.INTER_AREA)
                    item["jpg_interior_mae"] = float(np.abs(orig.astype(float)-rendered.astype(float))[valid].mean())
            out.append(item)
            act = r["applied"]
            if act:
                apply(agent, act, tilt)
            elif t != len(actions)-1:
                raise ValueError("Unexpected nonterminal STOP")
            delta = float(np.linalg.norm(at_state()-pos))
            total_travel += delta
            if t >= gate:
                branch_travel += delta
        suffix = [s for s in out if s["t"] >= gate]
        visible = [s for s in suffix if sum(s["legal_instance_pixels"].values())]
        matches = [s["rgb_exact"] for s in out if "rgb_exact" in s]
        return dict(uid=uid, arm=rows[0]["arm"], gate=gate, calibration_prefix=limit,
                    input= str(arm / "fork.jsonl"), action_sha=sha(np.asarray([r["applied"] for r in actions],np.uint8)),
                    dataset_sha256=data_sha, config=cfg_info, legal_ids=ids, t_count=len(out),
                    steps_rendered=len(matches), exact_rgb_count=sum(matches),
                    max_xy_error_m=max(s["xy_error_m"] for s in out),
                    suffix_frames=len(suffix), exact_suffix_rgb_count=sum(s["rgb_exact"] for s in suffix),
                    first_visible_t=visible[0]["t"] if visible else None, visible_count=len(visible),
                    max_visible_pixels=max((sum(s["legal_instance_pixels"].values()) for s in visible),default=0),
                    min_suffix_pre_legal_m=min((s["legal_m"] for s in suffix),default=None),
                    total_travel_m=total_travel, suffix_travel_m=branch_travel,
                    final_post_legal_m=distance(at_state()), steps=out)
    finally:
        eng.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arm", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prefix", type=int)
    args = p.parse_args()
    result = audit(args.root.resolve(), args.arm.resolve(), args.prefix)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ("steps","config")}))
