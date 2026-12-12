"""Bind a consumed online cue to legal instance labels; execute its frozen one-turn alternative."""
import argparse
from copy import copy
import fcntl
import gzip
import json
from pathlib import Path
import time

import numpy as np
import yaml

from bind_continuation_views import tensor_sha
from memory_pilot_followthrough import physical, read, read_arm, sha, write_once
from near_view_forks import common


def observe(raw, lib, service, category, ids, table, camera):
    rgb = lib.v.rgb_only(raw)
    depth = (raw["depth"].clip(.5, 5.) - .5) / 4.5
    semantic = raw["sem"]
    pixels = {str(i): int(np.count_nonzero(semantic == i)) for i in ids}
    encoded, boxes = service.target_boxes(rgb, category)
    top = None
    if boxes:
        best = boxes[0]
        mask = service.mask(encoded, best, rgb.shape[:2]).astype(bool)
        area = int(mask.sum())
        values, counts = np.unique(semantic[mask], return_counts=True)
        overlaps = dict(zip(values.tolist(), counts.tolist()))
        objects = sorted(overlaps, key=overlaps.get, reverse=True)
        support = {str(i): overlaps.get(i, 0) for i in ids}
        ious = {k: n / max(1, pixels[k] + area - n) for k, n in support.items()}
        top = dict(score=best["confidence"], xyxy=best["xyxy"], mask_area=area,
                   mask_sha=lib.v.sha(mask.tobytes()), legal_intersection=support, legal_iou=ious,
                   mask_labels=[dict(semantic_id=i, pixels=overlaps[i], category=table.get(i, {}).get("category"))
                                for i in objects[:5]])
    return dict(rgb_sha=tensor_sha(rgb[None]), depth_sha=tensor_sha(depth[None, ..., None]),
                image_pixels=int(semantic.size), positive_semantic_pixels=int(np.count_nonzero(semantic > 0)),
                legal_pixels=pixels, yolo_count=len(boxes), top=top, eye_xyz=camera.position.tolist(),
                rotation_wxyz=lib.v.sem.q_wxyz(camera.rotation))


def fork(arm, case, source_t, fork_t, native_render, args, modules):
    lib, service, _ = modules
    folder = Path(arm["record"]["record"])
    ident = read(folder / "identity.json")
    with gzip.open(ident["shard"], "rt") as stream:
        data = json.load(stream)
    ep = data["episodes"][ident["row_index"]]
    group = data["goals_by_category"][Path(ep["scene_id"]).name + "_" + ident["category"]]
    asset, = [a for a in read(args.manifest)["inventory"] if a["scene"] == ident["scene"]]
    actions = yaml.safe_load((folder / "hydra/.hydra/config.yaml").read_text())["habitat"]["task"]["actions"]
    tilt = {4: float(actions["look_up"]["tilt_angle"]), 5: -float(actions["look_down"]["tilt_angle"])}
    table = lib.v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
    geometry = lib.v.build_sim(asset, args.gpu, policy_mesh=True)
    try:
        agent = geometry.get_agent(0)
        lib.v.set_start(agent, ep)
        supported = [g for g in group if g.get("view_points")]
        mapped = lib.v.sem.goal_mapping(geometry.semantic_scene, table, supported, ident["category"])
        ids = [q["semantic_id"] for q in mapped["goals"] if not q["reasons"]]
        official = {str(q["semantic_id"]): str(g["object_id"]) for q, g in zip(mapped["goals"], supported) if not q["reasons"]}
        captures = {}
        for t in range(fork_t + 1):
            if t in (source_t, fork_t):
                camera = observe(geometry.get_sensor_observations(), lib, service, ident["category"], ids, table,
                                 agent.get_state().sensor_states["rgb"])
                ref = arm["prefix"][t]["pre"]
                camera["matches_recorded_camera"] = camera["rgb_sha"] == ref["rgb"] and camera["depth_sha"] == ref["depth"]
                captures[str(t)] = camera
                if not camera["matches_recorded_camera"]:
                    return dict(status="unbound_fork_source", captures=captures)
            if t < fork_t:
                lib.h.actuate(agent, arm["prefix"][t]["action"], tilt)
        lib.h.actuate(agent, case["latest"]["action"], tilt)
        reached = observe(geometry.get_sensor_observations(), lib, service, ident["category"], ids, table,
                          agent.get_state().sensor_states["rgb"])
        reached["identical_native_rgb_depth_steps"] = [r["t"] for r in arm["prefix"] if
            r["pre"]["rgb"] == reached["rgb_sha"] and r["pre"]["depth"] == reached["depth_sha"]]
    finally:
        geometry.close()
    if bool(mapped["aligned"]) != native_render["complete_legal_inventory"]:
        raise ValueError("Inconsistent replay inventories")
    desc = [e for e in arm["events"] if e["event"] == "surface" and e["t"] == source_t]
    live, = desc
    top = captures[str(source_t)]["top"]
    bound = bool(top and abs(top["score"] - live["score"]) < 1e-5 and
                 np.allclose(top["xyxy"], live["box"], rtol=0, atol=.001) and top["mask_area"] == live["mask_pixels"])
    labels = [k for k, v in top["legal_iou"].items() if v >= .5] if bound else []
    return dict(status="bound_cameras", official_goal_count=len(group), goals_with_viewpoints=len(supported),
                goal_mapping=mapped, semantic_to_official=official, source_live=live, measured_cameras=captures,
                bound_source_box_score_area=bound, original_mask_sha_logged="mask_sha" in live,
                unique_legal_replay_match=labels[0] if len(labels) == 1 else None,
                alternative= dict(action=case["latest"]["action"], pre_t=fork_t, post_t=fork_t + 1, view=reached))


def completed_receipts(study, direction):
    if not study:
        return None
    receipts = []
    for offset in read(study / "protocol.json")["fit_offsets"]:
        key = f"{offset:03d}"
        choices = (study / key / "comparison.json", study / "direct_receipt_view" / key / "comparison.json")
        receipt = next((p for p in choices if p.is_file()), None)
        if not receipt:
            return None
        receipts.append(receipt)
    receipt = direction / "comparison.json"
    if not receipt.is_file():
        return None
    return [*receipts, receipt]


def run(args):
    arm = read_arm(args.record)
    plan = read(args.audit)
    if plan["input_sha256"].get(str(args.record)) != sha(args.record):
        raise ValueError("Prior action audit did not use this arm")
    fork_t = plan["first_distinct_latest_with_no_intervening_unlogged_frame"]
    case, = [r for r in plan["rows"] if r["t"] == fork_t]
    source_t = case["source_times"][-1]
    trigger_t = plan["trigger"]
    reference_action = arm["prefix"][fork_t]["action"]
    if reference_action != case["native_action"] or case["latest"]["action"] == reference_action:
        raise ValueError("Invalid frozen first distinct one-action proposal")
    times = sorted({source_t, trigger_t, fork_t - 1, fork_t, fork_t + 1})
    args.out.mkdir(parents=True, exist_ok=False)
    write_once(args.out / "design.json", dict(code_sha=sha(Path(__file__)), record_sha=sha(args.record),
        audit_sha=sha(args.audit), manifest_sha=sha(args.manifest), uid=arm["record"]["uid"], times=times,
        source_t=source_t, trigger_t=trigger_t, fork_t=fork_t, alternative_action=case["latest"]["action"],
        reference_action=reference_action, scope="Freeze the one-action fork from the existing RGB-D-only audit. "
        "Ground truth is used only for measuring reached views. No rollout beyond that action."))
    modules = common(args)
    get_memory = modules[0].v.free_gpu_mib
    while True:
        receipts = None
        device = copy(args)
        if get_memory(args.gpu) < 6144:
            receipts = completed_receipts(args.completed_pilot, args.completed_direction)
            if receipts:
                device.gpu, device.lock = 3, args.post_terminal_lock
        priority = device.lock.with_suffix(".priority")
        if priority.exists() or get_memory(device.gpu) < 6144:
            time.sleep(5)
            continue
        with device.lock.open("a") as lock:
            try:
                # After every protected natural endpoint is saved, queue behind existing
                # policy users. Polling an exclusive lock can starve behind their queue.
                flags = fcntl.LOCK_EX if receipts else fcntl.LOCK_EX | fcntl.LOCK_NB
                fcntl.flock(lock, flags)
            except BlockingIOError:
                time.sleep(5)
                continue
            free = get_memory(device.gpu)
            if priority.exists() or free < 6144:
                continue
            write_once(args.out / "device.json", dict(physical_gpu=device.gpu, lock=str(device.lock),
                       free_mib_at_admission=free, prerequisite_receipts={str(p): sha(p) for p in receipts or []}))
            native = physical(arm, set(times), device, modules)
            for t in times:
                native["frames"][str(t)]["reference_sha256"] = {k: arm["prefix"][t]["pre"][k] for k in ("rgb", "depth")}
            bound = all(frame["rgb_bound"] and frame["depth_bound"] for frame in native["frames"].values())
            probe = fork(arm, case, source_t, fork_t, native, device, modules) if bound else dict(status="unbound_native_frames")
        break
    write_once(args.out / "views.json", dict(native=native, probe=probe, input_sha256=arm["provenance"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("record", "audit", "manifest", "library", "lock", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--gpu", type=int, default=2)
    for name in ("completed-pilot", "completed-direction", "post-terminal-lock"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if not (bool(args.completed_pilot) == bool(args.completed_direction) == bool(args.post_terminal_lock)):
        parser.error("All three post-terminal fallback arguments must be supplied together")
    run(args)
