"""Read frozen paired actions at 1, 3, 6 and 12 steps after the first actual departure."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import time


HORIZONS = (1, 3, 6, 12)
STEP = re.compile(r"^Step:\s*(\d+)\s*\|\s*Mode:\s*([^|]+?)\s*\|\s*Action:\s*(\d+)$")
CHECKED_WITHOUT_BOX = {
    "lost_target_reorient", "continue_turn", "opportunity_consumed", "motion_or_mode_changed",
    "no_recent_measured_surface", "no_bearing_change",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError("Changed registered study or analysis: " + str(path))
    else:
        with path.open("x", encoding="utf-8") as out:
            json.dump(value, out, allow_nan=False, indent=2)


def native_boxes(events):
    """Missing instrumentation yields unknown; a retained object map alone says nothing about the current image."""
    values = {}
    for event in events:
        t = event["t"]
        kind, reason = event["event"], event.get("reason")
        if kind == "surface" or (kind == "release" and reason == "new_box"):
            value = True
        elif kind == "decision" and reason == "current_target_box":
            value = True
        elif kind == "decision" and reason in CHECKED_WITHOUT_BOX:
            value = False
        else:
            continue
        if t in values and values[t] != value:
            raise ValueError("Contradictory live detections")
        values[t] = value
    return values


def read_arm(record_path):
    rec = read(record_path)
    folder = Path(rec["record"])
    prefix = lines(folder / "prefix.jsonl")
    events = lines(folder / "ch4_surface_memory.jsonl")
    outcome = read(folder / "outcome.json")["metrics"]["metrics"]
    modes = []
    with (folder / "worker.log").open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            m = STEP.fullmatch(line.strip())
            if m:
                if int(m[1]) != len(modes) or int(m[3]) != prefix[len(modes)]["action"]:
                    raise ValueError("Unbound native action/mode line")
                modes.append(m[2])
    if (len(modes) != len(prefix) or len(prefix) != rec["action_count"]
            or sha(folder / "prefix.jsonl") != rec["prefix_sha"]
            or sha(folder / "ch4_surface_memory.jsonl") != rec["trace_sha"]
            or int(outcome["success"]) != rec["success"]):
        raise ValueError("Per-arm trace or endpoint changed")
    if [q["t"] for q in prefix] != list(range(len(prefix))):
        raise ValueError("Incomplete action sequence")
    return dict(record=rec, modes=modes, prefix=prefix, boxes=native_boxes(events), events=events,
                terminal=dict(last_t=len(prefix)-1, final_action=prefix[-1]["action"],
                   native_stop_called=outcome.get("stop_called"), success=rec["success"], spl=rec["spl"],
                   legal_successful_stop=bool(prefix[-1]["action"] == 0 and rec["success"]),
                   final_distance_to_goal_m=outcome.get("distance_to_goal")),
                provenance={key: sha(folder / key) for key in
                            ("record.json", "worker.log", "prefix.jsonl", "ch4_surface_memory.jsonl", "outcome.json")})


def step_row(arm, t):
    row = arm["prefix"][t]
    mode = arm["modes"][t]
    return dict(t=t, action=row["action"], mode=mode, native_target_box=arm["boxes"].get(t),
                rgb_sha=row["pre"]["rgb"], depth_sha=row["pre"]["depth"])


def window(arm, t, h):
    end = arm["terminal"]["last_t"]
    observed = [step_row(arm, u) for u in range(t+1, min(t+h, end)+1)]
    positives = [u["t"] for u in observed if u["native_target_box"] is True]
    unknown = [u["t"] for u in observed if u["native_target_box"] is None]
    return dict(h=h, endpoint=observed[-1] if t+h <= end else None,
                actions_executed=[p["action"] for p in arm["prefix"][t:min(t+h,end+1)]],
                observed_steps=len(observed), first_observed_box_t=min(positives, default=None),
                unknown_box_steps=unknown, modes=dict(Counter(v["mode"] for v in observed)),
                first_goal_navigate_t=next((v["t"] for v in observed if v["mode"] == "navigate"), None),
                first_stair_mode_t=next((v["t"] for v in observed if "stair" in v["mode"]), None),
                terminal_if_executed=arm["terminal"] if end < t+h else None)


def summarize_physical(frames, first, horizon, source_instance, complete):
    steps = sorted(q["t"] for q in frames.values() if first < q["t"] <= first+horizon)
    seen = []
    same = []
    matched = []
    detected = []
    unknown_visibility = []
    unbound = []
    for t in steps:
        q = frames[str(t)]
        if not q["rgb_bound"] or not q["depth_bound"]:
            unbound.append(t)
            unknown_visibility.append(t)
            continue
        if q["yolo_count"]:
            detected.append(t)
        areas = q["legal_pixels"]
        if max(areas.values(), default=0) >= .01*q["image_pixels"]:
            seen.append(t)
        elif not complete:
            unknown_visibility.append(t)
        top = q["top"]
        if top and top["confidence"] >= .8 and top["unique_match"] is not None:
            matched.append(t)
            if source_instance == top["unique_match"]:
                same.append(t)
    return dict(h=horizon, observed=len(steps), unbound_steps=unbound,
                legal_visibility_unknown_steps=unknown_visibility,
                first_legal_visible_at_one_percent=min(seen, default=None),
                first_replay_target_box=min(detected, default=None),
                first_strong_legal_mask=min(matched, default=None),
                first_strong_original_instance_mask=min(same, default=None),
                source_instance_known=source_instance is not None)


def physical(arm, times, args, modules):
    """Offline privileged pixel/instance measurement, conditioned on exact native RGB and depth."""
    import yaml
    import numpy as np
    from bind_continuation_views import tensor_sha
    from source_pair import canonical

    source = Path(arm["record"]["record"])
    ident, selected = (read(source / name) for name in ("identity.json", "selected_live.json"))
    shard = Path(ident["shard"])
    if sha(shard) != ident["shard_sha256"]:
        raise ValueError("Episode shard changed")
    with gzip.open(shard, "rt") as stream:
        data = json.load(stream)
    ep = data["episodes"][ident["row_index"]]
    if (canonical(ep) != ident["episode_sha256"] or selected["index"] != str(ident["row_index"])
            or selected["scene"] != ident["scene"] or selected["start_position"] != ep["start_position"]
            or selected["start_rotation"] != ep["start_rotation"] or selected["category"] != ident["category"]):
        raise ValueError("Cannot bind the policy-selected training episode")
    group = data["goals_by_category"][Path(ep["scene_id"]).name + "_" + ident["category"]]
    goal_views = [[str(g["object_id"]), [v["agent_state"]["position"] for v in g["view_points"]]] for g in group]
    if canonical(goal_views) != selected["goal_views_sha"]:
        raise ValueError("Legal instance identity changed")
    asset, = [s for s in read(args.manifest)["inventory"] if s["scene"] == ident["scene"]]
    lib, service, _ = modules
    sim = lib.v.build_sim(asset, args.gpu, policy_mesh=True)
    try:
        agent = sim.get_agent(0)
        lib.v.set_start(agent, ep)
        table = lib.v.sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
        supported = [g for g in group if g.get("view_points")]
        mapping = lib.v.sem.goal_mapping(sim.semantic_scene, table, supported, ident["category"])
        ids = [g["semantic_id"] for g in mapping["goals"] if not g["reasons"]]
        cfg = yaml.safe_load((source / "hydra/.hydra/config.yaml").read_text())["habitat"]["task"]["actions"]
        tilt = {4: float(cfg["look_up"]["tilt_angle"]), 5: -float(cfg["look_down"]["tilt_angle"])}
        values = {}
        for t in range(max(times)+1):
            native = arm["prefix"][t]
            if t in times:
                raw = sim.get_sensor_observations()
                rgb = lib.v.rgb_only(raw)
                dn = (raw["depth"].clip(.5, 5.) - .5) / 4.5
                ok_rgb = tensor_sha(rgb[None, ...]) == native["pre"]["rgb"]
                ok_depth = tensor_sha(dn[None, ..., None]) == native["pre"]["depth"]
                item = dict(t=t, rgb_bound=ok_rgb, depth_bound=ok_depth)
                values[str(t)] = item
                if ok_rgb and ok_depth:
                    semantics = raw["sem"]
                    counts = {str(i): int(np.count_nonzero(semantics == i)) for i in ids}
                    enc, boxes = service.target_boxes(rgb, ident["category"])
                    top = None
                    if boxes:
                        box = boxes[0]
                        mask = service.mask(enc, box, rgb.shape[:2]).astype(bool)
                        overlaps = {str(i): int(np.count_nonzero(mask & (semantics == i))) for i in ids}
                        area = int(mask.sum())
                        ious = {k: n / max(1, counts[k] + area - n) for k, n in overlaps.items()}
                        matching = [key for key, val in ious.items() if val >= .5]
                        top = dict(confidence=box["confidence"], xyxy=box["xyxy"], mask_area=area,
                                   mask_sha=lib.v.sha(mask.tobytes()), iou=ious,
                                   unique_match=matching[0] if len(matching) == 1 else None)
                    item.update(legal_pixels=counts, image_pixels=int(rgb.shape[0]*rgb.shape[1]),
                                yolo_count=len(boxes), top=top)
            if t != max(times):
                lib.h.actuate(agent, native["action"], tilt)
        return dict(complete_legal_inventory=bool(mapping["aligned"]), frames=values)
    finally:
        sim.close()


def analyze(pair, args, modules):
    compared = read(pair)
    if compared["status"] != "bound":
        return dict(uid=compared["uid"], status="unbound_pair", reason=compared.get("reason"))
    arms = {k: read_arm(Path(compared[k])) for k in ("control", "candidate")}
    observed = [arm["prefix"] for arm in arms.values()]
    first = next((i for i, (l, r) in enumerate(zip(*observed)) if l["action"] != r["action"]), None)
    if first != compared["prefix"]["first_changed_action"] or first != compared["first_changed_step"]:
        raise ValueError("Disagreement about first actual action divergence")
    record = dict(uid=compared["uid"], first_action_divergence=first,
                  arms={name: dict(terminal=a["terminal"], files=a["provenance"]) for name,a in arms.items()},
                  comparison_sha=sha(pair))
    if first is None:
        record["status"] = "no_action_divergence"
        return record
    if not compared["prefix"]["predecision_inputs_equal"]:
        raise ValueError("Unequal inputs before first different action")
    record["status"] = "paired_departure"
    triggered, = [q for q in arms["candidate"]["events"] if q.get("triggered")]
    source_t = triggered["history"][-1]
    record.update(trigger_t=triggered["t"], latest_source_t=source_t,
                  later_candidate_overrides=[q["t"] for q in arms["candidate"]["events"]
                        if q["event"]=="decision" and q["native"] != q["executed"] and q["t"] > first])
    for name,a in arms.items():
        row = record["arms"][name]
        end = min(first + max(HORIZONS), a["terminal"]["last_t"])
        row.update(source=step_row(a, first), timeline=[step_row(a,t) for t in range(first+1,end+1)],
                   horizons=[window(a,first,h) for h in HORIZONS])
        if modules is not None:
            import fcntl
            import numpy as np
            times = {source_t, *range(first, end+1)}
            while True:
                if args.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(args.gpu) < 6144:
                    time.sleep(5)
                    continue
                with args.lock.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if args.lock.with_suffix(".priority").exists() or modules[0].v.free_gpu_mib(args.gpu) < 6144:
                        continue
                    rendered = physical(a, times, args, modules)
                break
            src = rendered["frames"][str(source_t)].get("top")
            logged, = [q for q in a["events"] if q["event"]=="surface" and q["t"]==source_t and q["measured"]]
            # The live trace saved the mask area but not its hash. Bind inputs, source
            # bbox, confidence and area, and label the instance as a replay estimate.
            ok = bool(src and np.allclose(src["xyxy"],logged["box"],atol=.001,rtol=0)
                      and abs(src["confidence"]-logged["score"])<1e-5 and src["mask_area"]==logged["mask_pixels"])
            rendered["source_live_box_score_area_equal"] = ok
            rendered["estimated_latest_source_instance"] = src["unique_match"] if ok else None
            rendered["horizons"] = [summarize_physical(rendered["frames"], first, h,
                rendered["estimated_latest_source_instance"], rendered["complete_legal_inventory"])
                for h in HORIZONS]
            row["offline_replay"] = rendered
    return record


def run(args):
    protocol = read(args.study / "protocol.json")
    expected = protocol["fit_offsets"]
    inputs = dict(protocol_sha=sha(args.study/"protocol.json"), code_sha=sha(Path(__file__)),
                  horizons=list(HORIZONS), replay=args.replay,
                  interpretation="The pre-action sensor at t+h is reached after h actions; STOP is counted only after its action. Compare first actual departure, retaining nondepartures. Actual detection, native mode and offline semantic truth are separate.")
    modules = None
    if args.replay:
        if not all((args.manifest,args.library,args.lock)):
            raise ValueError("Replay needs the frozen manifest, renderer library and shared GPU lock")
        from near_view_forks import common
        modules = common(args)
        inputs["manifest_sha"] = sha(args.manifest)
    args.out.mkdir(exist_ok=True, parents=True)
    write_once(args.out/"protocol.json",inputs)
    for offset in expected:
        p = args.study / f"{offset:03d}" / "comparison.json"
        if args.watch:
            while not p.exists():
                time.sleep(10)
        if p.exists():
            out = args.out/(f"{offset:03d}.json")
            if not out.exists():
                write_once(out, analyze(p, args, modules))
    present = [args.out/f"{i:03d}.json" for i in expected]
    if all(f.exists() for f in present):
        write_once(args.out/"complete.json", dict(rows={f.name: sha(f) for f in present},
                   status=dict(Counter(read(f)["status"] for f in present))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--library",type=Path)
    parser.add_argument("--lock",type=Path)
    parser.add_argument("--gpu",type=int,default=2)
    run(parser.parse_args())
