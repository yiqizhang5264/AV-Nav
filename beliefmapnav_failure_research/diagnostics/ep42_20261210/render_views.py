"""Render paired native actions from a registered historical couch observation."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    root, out = args.root, args.out
    src = root / "checkout/beliefmapnav_failure_research/scripts"
    named = root / "named_review_20261207/semantic"
    runtime = root / "experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json"
    sys.path[:] = [str(src), str(named), *filter(None, json.loads(runtime.read_text())["paths"])]
    import cv2
    import numpy as np
    import habitat_sim as hs
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from observe_named import observe
    from replay_full_opportunities import run_config
    uid = "p53SfW6mjZe:42"
    cv2.setNumThreads(1)
    idx = next(r for r in geo.read_csv(root / "data/episode_master_index.csv") if r["episode_uid"] == uid)
    run, flat, cfg_ref = run_config(Path(idx["provenance_path"]).with_name("stderr.log"))
    ep, mesh, key, groups, dsha = geo.episode_geometry(idx, run)
    def read_uid(path, field):
        with gzip.open(path, "rt") as stream:
            return next(r for r in map(json.loads, stream) if r[field] == uid)
    old = read_uid(named / "observations.jsonl.gz", "uid")
    rows = read_uid(root / "diagnostics/module_events_02/timeline.jsonl.gz", "episode_uid")["rows"]
    actions = [int(r["action"]) for r in rows]
    assert hashlib.sha256(bytes(actions)).hexdigest() == old["actions_sha256"]
    assert hs.__version__.split("+")[0] == "0.2.5"
    cfg, _ = motion.create_config(hs, idx, ep, mesh, run, flat)
    specs, camera, tilt = sem.camera_and_actions(hs, flat)
    depth = hs.CameraSensorSpec()
    depth.uuid, depth.sensor_type, depth.sensor_subtype = "depth", hs.SensorType.DEPTH, hs.SensorSubType.PINHOLE
    depth.resolution, depth.position, depth.orientation, depth.hfov = specs[0].resolution, specs[0].position, specs[0].orientation, specs[0].hfov
    cfg.agents[0].sensor_specifications = specs + [depth]
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = 0
    eng = hs.Simulator(hs.Configuration(cfg.sim_cfg, cfg.agents))
    goals = [g for g in geo.load_dataset(Path(idx["dataset_file"]))[0]["goals_by_category"][key] if g["view_points"]]
    table = sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh", ".semantic.txt")))
    mapping = sem.goal_mapping(eng.semantic_scene, table, goals, idx["target_category"])
    assert mapping["aligned"]
    ids = [v["semantic_id"] for v in mapping["goals"]]
    assert ids == [v["semantic_id"] for v in old["mapping"]["goals"]]
    views = np.concatenate([g[2] for g in groups])
    out.mkdir(exist_ok=False, parents=True)
    fork = 262
    tests = [("history_" + str(t), t, []) for t in [260, 262, 274, 275, 285]]
    for label, turn in [("left", 2), ("right", 3)]:
        tests.extend([(label + "30", fork, [turn]), (label + "60", fork, [turn, turn])])
    tests.append(("original_forward", fork, [1]))
    for n in [1, 2, 4]:
        for label, face in [("same", []), ("left", [2])]:
            tests.append((f"retreat{n}_{label}", fork, [3] * 6 + [1] * n + [2] * 6 + face))
    for label, side, undo in [("left", 2, 3), ("right", 3, 2)]:
        for n in [1, 2]:
            tests.append((f"side_{label}{n}", fork, [side]*3 + [1]*n + [undo]*3 + [2]))
    records = []
    try:
        for name, t, seq in tests:
            prefix = actions[:t] + seq
            pos = len(prefix)
            labels, depths = {}, {}
            images, _, frames, poses, _ = observe(hs, eng, ep, prefix + [0], sorted({t,pos}), views, tilt,
                                                   retain_labels=labels, retain_depth=depths)
            rgb = images[pos]
            legal = np.where(np.isin(labels[pos], ids), labels[pos], 0).astype(np.uint16)
            vals, counts = np.unique(legal, return_counts=True)
            info = frames[pos]
            arr = np.asarray(poses[t:pos+1])
            travel = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
            source_path = Path(idx["image_dir"]) / f"{t}.jpg"
            ref, _, valid, meta = sem.archived_panel(cv2, source_path, camera)
            thumb = cv2.resize(cv2.resize(images[t], tuple(meta["source_panel_size"])), sem.COMPARE_SIZE, interpolation=cv2.INTER_AREA)
            errors = sem.errors(ref, thumb, valid)
            anchor = next((v for v in old["selected"] if v["t"] == t), None)
            if anchor is not None:
                assert anchor["image_sha256"] == meta["sha256"]
                hist = {k: int((labels[t] == k).sum()) for k in ids}
                assert {k:n for k,n in hist.items() if n} == {o["id"]:o["px"] for o in anchor["replay_instances"]}
            assert errors["mae"] <= sem.GATES["max_mae"] and errors["p95"] <= sem.GATES["max_p95"]
            assert cv2.imwrite(str(out/(name + ".png")), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.savez_compressed(out/(name + ".npz"), depth=depths[pos], labels=legal)
            records.append(dict(name=name, step=t, actions=seq, action_count=len(seq), forward_count=seq.count(1),
                                rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                                prefix_rgb_sha256=hashlib.sha256(images[t].tobytes()).hexdigest(),
                                frame_path=str(source_path), registered_errors=errors, source_frame_sha=meta["sha256"],
                                depth_sha256=hashlib.sha256(depths[pos].tobytes()).hexdigest(),
                                pix_by_legal_id={int(k):int(n) for k,n in zip(vals,counts) if k},
                                legal_distance=info["pre_distance_m"], world_position=info["pre_xyz"],
                                camera_wxyz=info["sensor_rotation_wxyz"], camera_position=info["sensor_position"],
                                translation=float(np.linalg.norm(arr[-1]-arr[0])), path=travel))
        assert len({r["prefix_rgb_sha256"] for r in records if r["step"] == fork}) == 1
        with (out/"views.json").open("x") as fo:
            json.dump(records, fo, indent=2)
        with (out/"render.json").open("x") as fo:
            json.dump(dict(uid=uid, ids=ids, config=cfg_ref, habitat=hs.__version__, source=idx["stdout_path"],
                           dataset_hash=dsha, gpu=os.getenv("CUDA_VISIBLE_DEVICES"), action_hash=old["actions_sha256"],
                           source_sha=geo.checksum(Path(__file__)), terminal_threshold=flat["habitat.task.measurements.success.success_distance"]), fo, indent=2)
        print("Rendered and registered", len(records), "views", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
