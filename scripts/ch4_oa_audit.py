"""Read-only post-episode comparison of G0..G3. Never import from the policy.

Usage: python -B scripts/ch4_oa_audit.py /absolute/path/to/run_root
Reads <root>/G0/{executed.json,...} and <root>/sem_G0.json, etc.
JSON is written to stdout. Missing arms and incomplete episodes remain explicit.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re

from PIL import Image


UID, T0, SID = "p53SfW6mjZe:42", 190, 561
# Independent trip01 geometry proxy from the offline OA comparison, not a GT label.
YAW = -99.12346488832145
OLD = "ch4_full_s42_20261218_a"
EPISODE = "2d374308637a96fc3cc39c53e42055cf3b9cada949d83d0f5b1264f4e261c998"
SPEC = "c79ffbde698e8ed8d8fa18eb8883b53291353413e2c818245b07ead6384795e7"
PRE = "42050a8b6f94791bc4ed7a8db2de0cfde571d1e189afb1047312164c3437cd83"
ACT = "0783ce9259ded9617d01c933241be17c68fc37ecc2e6c13c554d0785c33abe0d"
REQUIRED = ("prefix.jsonl", "active/events.jsonl", "identity.json", "launch.json",
            "exit.json", "executed.json", "outcome.json", "final_result.txt",
            "selected_live.json", "active/hook_digest.json", "single_env.json",
            "live_slam.jsonl", "hydra_overrides.json", "worker.log")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def prefix_check(trace):
    return dict(pre_0_190=len(trace) > T0 and
                digest(json.dumps([x["pre"] for x in trace[:T0+1]], sort_keys=True).encode()) == PRE,
                actions_0_189=len(trace) >= T0 and digest(bytes(x["action"] for x in trace[:T0])) == ACT)


def fork(trace, ref):
    if not ref:
        return None
    def first(k):
        return next((a["t"] for a, b in zip(trace, ref) if a[k] != b[k]), None)
    return dict(first_action_t=first("action"), first_observation_t=first("pre"),
                overlap_steps=min(len(ref), len(trace)), length_delta=len(trace)-len(ref))


def terminal(d, trace, events):
    spec = read(d/"identity.json")
    live = read(d/"selected_live.json")
    env, launch = read(d/"single_env.json"), read(d/"launch.json")
    slam, = lines(d/"live_slam.jsonl")
    rc, run, printed = (read(d/f) for f in ("exit.json", "executed.json", "outcome.json"))
    require(rc["returncode"] == 0 and not any((d/p).exists() for p in ("failed_requests.jsonl", "INVALID.txt")),
            "worker exit or failed service request")
    require(spec["episode_sha256"] == env["sha256_episode"] == EPISODE and
            env["spec_sha256"] == SPEC and run["uid"] == printed["identity"] == UID and
            spec["row_index"] == int(live["index"]) == 42 and
            all(spec[k] == live[k] for k in ("scene", "category", "goal_views_sha", "start_position", "start_rotation")),
            "dataset identity mismatch")
    require(rc["cap"] == env["budget"] == launch["step_budget"] == 500 and env["seed"] == 100 and
            not printed["truncated_protocol"] and abs(slam["effective"]-.15) < 1e-6, "protocol mismatch")
    n = len(trace)
    times = list(range(n))
    actions = [x["action"] for x in trace]
    require([x["t"] for x in trace] == [x["t"] for x in events if x["event"] == "obs"] == times and
            all(x["t"] in range(n) for x in events), "trace step gaps")
    require(0 < n <= 500 and (actions[-1] == 0 or n == 500) and 0 not in actions[:-1], "truncated trajectory")
    worker = (d/"worker.log").read_text(encoding="utf8", errors="replace")
    steps = re.findall(r"Step: (\d+) \| Mode: ([^|]+) \| Action: (\d+)", worker)
    require([int(s[0]) for s in steps] == times and
            actions == run["actions"] == printed["actions"] == [int(s[2]) for s in steps] and
            run["steps"] == n == printed["steps"] and digest(bytes(actions)) == run["executed_sha256"],
            "executed actions disagree")
    final = (d/"final_result.txt").read_text(encoding="utf8")
    metrics, = [ast.literal_eval(s) for s in re.findall(r"episode stats: (.*)", final)]
    reason, = re.findall(r"failure reason: (.*)", final)
    require(run["metrics"] == printed["metrics"] and metrics == run["metrics"]["metrics"] and
            reason == run["metrics"]["failure_reason"] and
            metrics["success"] == int(actions[-1] == 0 and metrics["distance_to_goal"] < .1),
            "terminal metrics disagree")
    overrides = {e["t"] for e in events if e["event"] == "override"}
    jumps = [math.dist(a["gps"], b["gps"]) for a, b in zip(trace, trace[1:])]
    return dict(steps=n, ending="stop" if actions[-1] == 0 else "budget", reason=reason,
                success=metrics["success"], spl=metrics["spl"], soft_spl=metrics["soft_spl"],
                distance_m=metrics["distance_to_goal"], seconds=rc["seconds"], last_mode=steps[-1][1].strip(),
                before_t190_seconds=sum(x["elapsed_s"] for x in trace[:T0]),
                action_sha256=run["executed_sha256"], override_steps=len(overrides),
                pre_action_path_m=sum(jumps), override_path_observed_m=sum(x for i, x in enumerate(jumps) if i in overrides),
                last_displacement_unobserved=actions[-1] == 1,
                environment=dict(launch=launch, single=env, slam=slam, dataset=spec["shard_sha256"],
                                 hook_digest=read(d/"active/hook_digest.json"), hydra=read(d/"hydra_overrides.json")))


def load_replay(d, path, out):
    sem = read(path)
    require(sem["uid"] == UID and sem["dataset"] == out["environment"]["dataset"] and
            sem["exit_code"] == 0 and sem["goal_mapping"]["aligned"] and
            SID in [x["semantic_id"] for x in sem["goal_mapping"]["goals"]], "replay identity mismatch")
    for name in ("prefix.jsonl", "active/events.jsonl"):
        sha, = [v for k, v in sem["inputs"].items() if k.endswith("/"+name)]
        require(digest((d/name).read_bytes()) == sha, "replay input hash mismatch: "+name)
    rows = {r["t"]: r for r in sem["rows"]}
    require(sem["steps"] == out["steps"] and len(rows) == len(sem["rows"]) == sem["n_rgb_exact"] ==
            sem["n_checked"] and all(x["rgb_exact"] for x in rows.values()) and
            0 in rows and out["steps"]-1 in rows, "incomplete or non-identical replay")
    require(abs(sem["terminal"]-out["distance_m"]) < 1e-3, "replay distance mismatch")
    return rows, dict(checked=len(rows), path_m=sem["path_m"], distance_m=sem["terminal"],
                      version=sem["version"], commit=sem["commit"], sha256=digest(path.read_bytes()))


def target_stats(row, review):
    obj = next((x for x in row["goal_instances"] if x["sid"] == SID), None)
    pixels = obj["pixels"] if obj else 0
    result = dict(pixels=pixels, frame_fraction=pixels/(640*480), touches_edge=bool(obj and any(obj["edge_pixels_LRTB"])))
    if review:
        b = row["review_box"]
        require(b and b["xyxy"] == [round(a) for a in review["bbox"]] and b["n"] > 0, "review box mismatch")
        hits = b["hits"].get(str(SID), 0)
        result.update(box_target_pixels=hits, box_purity=hits/b["n"],
                      visible_pixels_in_box=hits/pixels if pixels else None, top=b["top"][:3])
    return result


def yaw_error(yaw):
    return abs((yaw-YAW+180) % 360-180)


def inspect_events(d, trace, events, replay):
    # A repair only replaces the failed slot. Keep the previously accepted goals.
    active, shots, requests, orientations, plans = {}, {}, [], [], []
    obs = {e["t"]: e for e in events if e["event"] == "obs"}
    triggers, failures, updates = [], [], []
    model, predictions = None, {}
    for e in events:
        kind, t = e["event"], e["t"]
        if kind == "trigger":
            triggers.append(e)
        elif kind == "update":
            updates.append(dict(t=t, center=e["geometry"]["center"], drift=e["drift"],
                                yaw=e["geometry"]["front_yaw_deg"], updated=e["info"]["updated"]))
        elif kind == "oa_loaded":
            model = e["meta"]
            require(model["ready"] and model["model"] == ("v2" if d.name == "G2" else "v1"),
                    "orientation model mismatch")
        elif kind == "oa_prediction":
            src = e["observation"]
            step, i = src["t"], src["index"]
            pred = src["prediction"]
            require(model and pred["ok"] and pred["model"] == model["model"] and step <= t,
                    "invalid or future OA inference")
            require(src["box"] == [round(x) for x in obs[step]["boxes"][i][0]] and
                    src["pose"] == [obs[step]["yaw"], obs[step]["pitch"]], "prediction source mismatch")
            crop = d/"active"/("oa_%04d_%02d.png" % (step, i))
            require(digest(crop.read_bytes()) == pred["sha"], "OA crop mismatch")
            predictions[step, i] = dict(src, used_at=t, track=e["track"])
            if replay is not None:
                box = replay[step]["raw_boxes"][i]
                require(box["xyxy"] == src["box"], "replay detection crop mismatch")
                predictions[step, i]["target_pixels"] = box["hits"].get(str(SID), 0)
        elif kind == "orientation":
            require(e["method"] == d.name and e["source_t"] <= t, "wrong arm or future observation used")
            require(all(tuple(k) in predictions and k[0] <= t for k in e["keys"]), "unverified OA source")
            orientations.append(e)
        elif kind == "proposal":
            g, plan = e["geometry"], e["plan"]
            plans.append(dict(t=t, rid=e["rid"], track=e["track"], repair=e["repair"], center=g["center"],
                              size=g["size"], yaw=g["front_yaw_deg"], reason=e["report"].get("reason"),
                              eligible=e["report"].get("eligible"), proposed=plan, scheduled=None))
        elif kind == "station_order":
            row = plans[-1]
            require(row["t"] == t and row["proposed"] and e["queue"], "station without proposal")
            plan = row["proposed"]
            if row["repair"]:
                i = "ABC".index(e["queue"][0])
                goals = list(active["goals"])
                goals[i] = plan["goals"][i]
                active = dict(active, goals=goals)
            else:
                active = plan
            key = digest(json.dumps(active, sort_keys=True).encode())
            require(key == e["plan_key"], "effective plan hash mismatch")
            row["scheduled"] = {s: active["goals"]["ABC".index(s)]["xy"] for s in e["queue"]}
        elif kind in ("station_failure", "return_to_native"):
            failures.append(e)
        elif kind == "exposure":
            with Image.open(d/"active"/(e["name"]+".png")) as im:
                require(im.size == (640, 480) and im.mode == "RGB", "unexpected sensor image")
                rgb = im.tobytes()
            require(digest(str(("|u1", (1,480,640,3))).encode()+rgb) == trace[t]["pre"]["rgb"], "exposure mismatch")
            shots[e["name"]] = dict(t=t, station=e["slot"], goal=e["goal"], xy=e["actual"],
                                    yaw=obs[t]["yaw"], pitch=obs[t]["pitch"], rgb_sha256=digest(rgb),
                                    accepted=bool(e["check"]["valid"] and e["projected"]),
                                    supported=e["check"].get("supported"), reviewed=False)
        elif kind == "review_request":
            views = e["views"]
            require(e["plan"] == active and 1 <= len(views) == len(active["groups"]) <= 3 and
                    set(active["representatives"]) == set(v["station"] for v in views), "review plan mismatch")
            for v in views:
                r = shots[v["name"]]
                require(v["t"] == r["t"] <= t and r["accepted"] and v["valid"] and v["revalidated"] and
                        v["designated"] and v["track_id"] == active["track_id"] and v["round_id"] == active["round_id"]
                        and v["plan_key"] == key and v["rgb_sha256"] == r["rgb_sha256"] and
                        v["pose"] == [*r["xy"], r["yaw"], r["pitch"]] and
                        v["station"] == r["station"] and not r["reviewed"], "review source mismatch")
                r.update(reviewed=True, bbox=v["bbox"])
            requests.append(dict(t=t, rid=active["round_id"], views=[v["name"] for v in views]))
        elif kind == "review_response":
            requests[-1]["model"] = e["answer"]["model"]
        elif kind == "review":
            require(requests[-1]["t"] == t and len(requests[-1]["views"]) == e["k"], "review response mismatch")
            requests[-1].update(result=e["result"])
    require(all("model" in r and "result" in r for r in requests), "missing Qwen review response")
    if replay is not None:
        for r in shots.values():
            r["target561"] = target_stats(replay[r["t"]], r if r["reviewed"] else None)
    reviewed = [r for r in shots.values() if r["reviewed"]]
    n = len(reviewed)
    counts = dict(exposures=len(shots), accepted=sum(s["accepted"] for s in shots.values()), reviewed=n)
    if replay is not None and n:
        counts.update(visible_in_rgb=sum(r["target561"]["pixels"] > 0 for r in reviewed),
                      visible_in_box=sum(r["target561"]["box_target_pixels"] > 0 for r in reviewed),
                      mean_box_purity=sum(r["target561"]["box_purity"] for r in reviewed)/n)
    return dict(triggers=triggers, orientations=orientations, updates=updates, plans=plans, oa_model=model,
                predictions=list(predictions.values()),
                oa_inference_ms=sum(p["prediction"]["ms"] for p in predictions.values()),
                failures_or_handoffs=failures, shots=shots, counts=counts, reviews=requests)


def audit(d, sem, old, g0):
    result = dict(path=str(d), terminal_valid=False, issues=[])
    missing = [name for name in REQUIRED if not (d/name).is_file()]
    if missing:
        result["missing"] = missing
        result["issues"].append("incomplete run" if d.exists() else "missing arm")
        if (d/"exit.json").is_file():
            result["exit"] = read(d/"exit.json")
        return result
    trace = lines(d/"prefix.jsonl")
    events = lines(d/"active/events.jsonl")
    check = prefix_check(trace)
    result.update(prefix_vs_run03=check, fork_vs_run03=fork(trace, old), fork_vs_G0=fork(trace, g0))
    result.update(terminal(d, trace, events), terminal_valid=True)
    try:
        replay, result["replay"] = load_replay(d, sem, result)
    except Exception as exc:
        replay = None
        result["issues"].append("semantic replay: "+repr(exc))
    result.update(inspect_events(d, trace, events, replay))
    start = next((e for e in result["triggers"] if e["t"] == T0), None)
    check["same_lineage_and_points"] = bool(start and start["lineage"] == [[186,0],[190,0]] and start["points"] == 3106)
    check["same_trigger_geometry"] = bool(start and
        math.dist(start["geometry"]["center"], [-1.9014726906,-5.8248352378]) < 1e-4 and
        math.dist(start["geometry"]["size"], [1.6,.85,.8089441714]) < 1e-4 and
        abs(start["geometry"]["front_yaw_deg"] + 169.61165829) < .001)
    result["matched_t190"] = all(check.values())
    if not result["matched_t190"]:
        result["issues"].append("t190 not paired")
    elif start:
        for p in result["plans"]:
            if p["track"] == start["track"]:
                p["yaw_error_proxy_deg"] = yaw_error(p["yaw"])
    if d.name in ("G1", "G2", "G3"):
        plans = [(p["track"], p["t"], p["rid"], p["yaw"]) for p in result["plans"] if not p["repair"]]
        used = [(p["track"], p["t"], p["rid"], p["yaw"]) for p in result["orientations"]]
        if used != plans or (start and not used):
            result["issues"].append("orientation/plan mismatch")
    return result


def compare(root):
    candidates = [base/OLD/"run03"/"prefix.jsonl" for base in
                  (root.parent, Path("/home/zyq/AV-Nav/runs"), Path(__file__).resolve().parents[3]/"runs")]
    old = next((lines(p) for p in candidates if p.is_file() and all(prefix_check(lines(p)).values())), [])
    cases = {f"G{i}": (root/f"G{i}", root/f"sem_G{i}.json") for i in range(4)}
    if root.name == OLD and (root/"run03").is_dir():
        cases = {"run03": (root/"run03", root/"sem_run03_1.json")}
    arms, base = {}, []
    for name, (d, sem) in cases.items():
        try:
            row = audit(d, sem, old, base)
            if name == "G0" and row["terminal_valid"]:
                base = lines(d/"prefix.jsonl")
                row["fork_vs_G0"] = fork(base, base)
            arms[name] = row
        except Exception as exc:
            arms[name] = dict(path=str(d), terminal_valid=False, issues=[repr(exc)])
    if "G0" in arms and arms["G0"]["terminal_valid"]:
        base = arms["G0"]
        for name, row in arms.items():
            if not row["terminal_valid"]:
                continue
            before, after = base["environment"], row["environment"]
            if any(before["launch"][k] != after["launch"][k] for k in ("policy_sha256","runtime","source_manifest")):
                row["issues"].append("different backbone")
            if row["matched_t190"] and base["matched_t190"]:
                row["delta_vs_G0"] = {k:row[k]-base[k] for k in ("success","spl","steps","seconds","distance_m")}
                if "replay" in base and "replay" in row:
                    row["delta_vs_G0"]["path_m"] = row["replay"]["path_m"]-base["replay"]["path_m"]
    return dict(uid=UID, instance=SID, proxy_yaw_deg=YAW, run03_trace_loaded=bool(old),
                all_four_paired=len(arms)==4 and all(not a["issues"] for a in arms.values()), arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(compare(parser.parse_args().root.resolve()), allow_nan=False, indent=2))
