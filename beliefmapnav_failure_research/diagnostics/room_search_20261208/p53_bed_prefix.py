"""Register all 500 recorded views, test the nine historical VQA rejects, and turn once from step 160."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import habitat_sim as hs
import magnum as mn
import numpy as np


def one_line(path, uid):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return next(r for r in map(json.loads, f) if r["episode_uid"] == uid)


def intervals(steps):
    runs = []
    for t in steps:
        if runs and runs[-1][-1] == t - 1:
            runs[-1][-1] = t
        else:
            runs.append([t, t])
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    src = a.root / "checkout/beliefmapnav_failure_research/scripts"
    sys.path.insert(0, str(src))
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import run_config

    uid = "p53SfW6mjZe:49"
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    frames = a.out / "frames"
    frames.mkdir()
    idx = next(r for r in geo.read_csv(a.root / "data/episode_master_index.csv") if r["episode_uid"] == uid)
    rows = one_line(a.root / "diagnostics/module_events_02/timeline.jsonl.gz", uid)["rows"]
    expected = one_line(a.root / "diagnostics/full_opportunities_01/episodes.jsonl", uid)["cached_distance_trace_m"]
    run, flat, cfg_ref = run_config(Path(idx["provenance_path"]).with_name("stderr.log"))
    ep, mesh, goalkey, groups, dsha = geo.episode_geometry(idx, run)
    specs, camera, tilt = sem.camera_and_actions(hs, flat)
    cfg, _ = motion.create_config(hs, idx, ep, mesh, run, flat)
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = 0
    cfg.agents[0].sensor_specifications = specs
    eng = hs.Simulator(hs.Configuration(cfg.sim_cfg, cfg.agents))
    ag = eng.get_agent(0)
    goals = [g for g in geo.load_dataset(Path(idx["dataset_file"]))[0]["goals_by_category"][goalkey] if g["view_points"]]
    table = sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh", ".semantic.txt")))
    mapping = sem.goal_mapping(eng.semantic_scene, table, goals, "bed")
    assert mapping["aligned"] and hs.__version__.split("+")[0] == "0.2.5"
    ids = [v["semantic_id"] for v in mapping["goals"]]
    distance = geo.distance_query(hs, eng.pathfinder, np.concatenate([g[2] for g in groups]))

    def reset():
        pose = ag.get_state()
        pose.position, pose.rotation, pose.sensor_states = ep["start_position"], ep["start_rotation"], {}
        ag.set_state(pose, True)

    def act(action):
        if action in (1, 2, 3):
            ag.act(action)
        elif action in tilt:
            rot = mn.Quaternion.rotation(mn.Deg(tilt[action]), mn.Vector3.x_axis())
            for sensor in ag._sensors.values():
                sensor.node.rotation = sensor.node.rotation * rot
        else:
            raise ValueError(action)

    def observation():
        obs = eng.get_sensor_observations()
        rgb = np.ascontiguousarray(obs["rgb"][:, :, :3])
        labels = obs["semantic"]
        pixels = {int(sid): int(n) for sid, n in zip(*np.unique(labels, return_counts=True)) if sid in ids}
        return rgb, labels, pixels

    def save_images(stem, rgb, labels):
        assert cv2.imwrite(str(frames / (stem + ".png")), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        mask = np.where(np.isin(labels, ids), labels, 0).astype(np.uint16)
        assert cv2.imwrite(str(frames / (stem + "_mask.png")), mask)

    reset()
    assert len(rows) == 500 and len(expected) == 501
    records, thumbs, archives = [], [], []
    origin_digest = None
    for t, row in enumerate(rows):
        assert t == row["policy_step"]
        rgb, labels, pixels = observation()
        if t == 160:
            origin_digest = hashlib.sha256(rgb).hexdigest()
        rejected = any(ev["event"] == "vqa_reject" for ev in row["events"])
        if rejected or t == 160:
            save_images(f"original_{t}", rgb, labels)
        path = Path(idx["image_dir"]) / f"{t}.jpg"
        ref, _, valid, meta = sem.archived_panel(cv2, path, camera)
        thumb = cv2.resize(cv2.resize(rgb, tuple(meta["source_panel_size"])), sem.COMPARE_SIZE, interpolation=cv2.INTER_AREA)
        photos = sem.errors(ref, thumb, valid)
        pixel_gate = (photos["mae"] <= sem.GATES["max_mae"] and photos["p95"] <= sem.GATES["max_p95"]
                      and meta["used_fraction_below_title"] >= sem.GATES["min_image_fraction"])
        d = distance(ag.get_state().position)
        records.append(dict(t=t, action=row["action"], mode=row["mode"], source_line=row["action_line"], vqa_reject=rejected,
                            events=row["events"], legal_pixels=sum(pixels.values()), by_id=pixels, distance_m=d,
                            cached_distance_m=expected[t], own_mae=photos["mae"], own_p95=photos["p95"],
                            pixel_gate=pixel_gate, archived_sha256=meta["sha256"]))
        thumbs.append(thumb)
        archives.append((ref, valid))
        act(row["action"])
    terminal_error = abs(distance(ag.get_state().position) - expected[-1])
    geo_err = max(abs(r["distance_m"] - r["cached_distance_m"]) for r in records)
    for t, rec in enumerate(records):
        r, valid = archives[t]
        near = [i for i in [t-1, t+1] if 0 <= i < len(rows)]
        scores = [sem.errors(r, thumbs[i], valid)["mae"] for i in near]
        rec["neighbor_margin"] = min(scores) - rec["own_mae"]
        rec["unique_neighbor"] = rec["neighbor_margin"] >= sem.GATES["min_wrong_frame_margin"]
        rec["neighbor_same_legal_counts"] = all(records[i]["by_id"] == rec["by_id"] for i, val in zip(near, scores)
                                                  if val - rec["own_mae"] < sem.GATES["min_wrong_frame_margin"])
    branches = []
    for name, turn in [("original", None), ("left30", 2), ("right30", 3)]:
        reset()
        for row in rows[:160]:
            act(row["action"])
        pre, _, _ = observation()
        assert hashlib.sha256(pre).hexdigest() == origin_digest
        pos = ag.get_state().position.copy()
        if turn:
            act(turn)
        rgb, labels, pixels = observation()
        save_images("t160_" + name, rgb, labels)
        branches.append(dict(name=name, action=turn, legal_pixels=sum(pixels.values()), by_id=pixels,
                             body_shift_m=float(np.linalg.norm(ag.get_state().position-pos)),
                             rgb_sha256=hashlib.sha256(rgb).hexdigest()))
    eng.close()
    assert terminal_error <= .01 and geo_err <= .01
    out = dict(uid=uid, script_sha256=geo.checksum(Path(__file__)), dataset_sha256=dsha, config=cfg_ref,
               source=idx["stdout_path"], image_dir=idx["image_dir"], habitat=hs.__version__, python=sys.executable,
               action_sha256=hashlib.sha256(bytes(r["action"] for r in rows)).hexdigest(),
               gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), goal_ids=ids, max_geometry_error_m=geo_err,
               terminal_error_m=terminal_error, original_rgb_pixel_gate=sum(r["pixel_gate"] for r in records),
               unique_neighbor=sum(r["unique_neighbor"] and r["pixel_gate"] for r in records),
               vqa_steps=[r["t"] for r in records if r["vqa_reject"]],
               replay_nonzero_intervals=intervals(r["t"] for r in records if r["legal_pixels"] > 0),
               replay_1pct_intervals=intervals(r["t"] for r in records if r["legal_pixels"] >= 3072),
               maximum=max(records, key=lambda r:r["legal_pixels"]), t160_turns=branches)
    with (a.out / "trajectory.jsonl").open("x") as f:
        for r in records:
            print(json.dumps(r), file=f)
    with (a.out / "summary.json").open("x") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
