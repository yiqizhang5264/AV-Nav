"""Outcome-blind first-cue RGB-D view experiment on a sealed HM3D source fold.

This diagnostic uses the deployed YOLO/MobileSAM services. It has no Qwen calls
and never executes the navigation policy or issues an episode STOP.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


RESEARCH = Path("/home/zyq/BeliefMapNav-repro/beliefmapnav_failure_research")
DEPLOY = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
ALIASES = dict(sofa="couch", tv_monitor="tv", plant="potted plant",
               chair="chair", bed="bed", toilet="toilet")
PLANS = dict(stay=[], left=[2], right=[3], forward=[1],
             diagonal_left=[2, 1, 3], diagonal_right=[3, 1, 2])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Services:
    def __init__(self, args):
        self.urls = {"yolov7": f"http://127.0.0.1:{args.yolo_port}/yolov7",
                     "mobile_sam": f"http://127.0.0.1:{args.sam_port}/mobile_sam"}
        self.http = requests.Session()
        self.http.trust_env = False

    def call(self, route, payload):
        for attempt in range(3):
            try:
                rsp = self.http.post(self.urls[route], json=payload, timeout=(3, 60))
                rsp.raise_for_status()
                return rsp.json()
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(1 << attempt)

    def target_boxes(self, rgb, category):
        encoded = wire.image_to_str(rgb, quality=90)
        raw = self.call("yolov7", {"image": encoded})
        h, w = rgb.shape[:2]
        boxes = []
        check(len(raw["boxes"]) == len(raw["phrases"]) == len(raw["logits"]), "Malformed YOLO response")
        for phrase, coords, score in zip(raw["phrases"], raw["boxes"], raw["logits"]):
            if phrase == ALIASES[category]:
                check(len(coords) == 4 and all(-.01 <= n <= 1.01 for n in coords), "Unexpected YOLO box encoding")
                boxes.append(dict(xyxy=(np.asarray(coords) * [w,h,w,h]).tolist(), confidence=float(score)))
        return encoded, sorted(boxes, key=lambda b: -b["confidence"])

    def mask(self, encoded, box, shape):
        raw = self.call("mobile_sam", {"image": encoded, "bbox": box["xyxy"]})
        return wire.str_to_bool_arr(raw["cropped_mask"], shape).astype(bool)


def build_sim(asset, gpu, policy_mesh=False):
    cfg = hs.SimulatorConfiguration()
    cfg.scene_id = asset["assets"]["visual"]["path"]
    cfg.scene_dataset_config_file = asset["scene_config"]["path"]
    cfg.gpu_device_id = gpu
    cfg.enable_physics = False
    cfg.allow_sliding = False
    cfg.create_renderer = cfg.requires_textures = cfg.load_semantic_mesh = True
    body = hs.AgentConfiguration()
    body.height, body.radius = .88, .18
    spec = []
    for name, kind in (("rgb", hs.SensorType.COLOR), ("depth", hs.SensorType.DEPTH), ("sem", hs.SensorType.SEMANTIC)):
        s = hs.CameraSensorSpec()
        s.uuid, s.sensor_type, s.sensor_subtype = name, kind, hs.SensorSubType.PINHOLE
        s.resolution, s.position, s.hfov = [480, 640], [0,.88,0], 79
        spec.append(s)
    if policy_mesh:
        nav = hs.nav.NavMeshSettings()
        nav.set_defaults()
        nav.agent_radius, nav.agent_height = body.radius, body.height
        nav.include_static_objects = False
        cfg.navmesh_settings = nav
    body.sensor_specifications = spec
    body.action_space = {1: hs.ActionSpec("move_forward", hs.ActuationSpec(amount=.25)),
                         2: hs.ActionSpec("turn_left", hs.ActuationSpec(amount=30)),
                         3: hs.ActionSpec("turn_right", hs.ActuationSpec(amount=30))}
    sim = hs.Simulator(hs.Configuration(cfg, [body]))
    if not policy_mesh:
        check(sim.pathfinder.load_nav_mesh(asset["assets"]["navmesh"]["path"]), "Archived navmesh failed to load")
    return sim


def free_gpu_mib(gpu):
    cmd=["nvidia-smi","--id="+str(gpu),"--query-gpu=memory.free","--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd,text=True).strip())


def wait_for_memory(gpu, threshold):
    while threshold and free_gpu_mib(gpu)<threshold:
        print(f"Waiting without renderer: physical GPU {gpu} currently below {threshold} MiB free",flush=True)
        time.sleep(20)


def set_start(agent, ep):
    state = agent.get_state()
    state.position, state.rotation = ep["start_position"], ep["start_rotation"]
    state.sensor_states = {}
    agent.set_state(state, True)


def rgb_only(obs):
    return np.ascontiguousarray(obs["rgb"][:,:,:3])


def plan_pose(sequence):
    import numpy as np
    yaw, dx, dz = 0., 0., 0.
    for cmd in sequence:
        if cmd == 1:
            dx += .25*np.sin(yaw)
            dz += .25*np.cos(yaw)
        else:
            yaw += np.deg2rad(-30 if cmd == 2 else 30)
    return yaw, dx, dz


def view_plans(depth, mask, extended):
    import numpy as np
    plans = dict(PLANS)
    if not extended:
        return plans
    y,x = np.where(mask & np.isfinite(depth) & (depth>=.5) & (depth<=5))
    focal = 320/np.tan(np.deg2rad(79/2))
    anchor = None
    if len(x):
        z = depth[y,x]
        anchor = np.median((x-320)*z/focal), np.median(z)
    for direction, orientation in (("ahead",[]), ("retreat",[3]*6), ("side_left",[2]*3), ("side_right",[3]*3)):
        for steps in (2,4):
            moves = orientation+[1]*steps
            yaw, dx, dz = plan_pose(moves)
            desired = 0 if anchor is None else np.rad2deg(np.arctan2(anchor[0]-dx, anchor[1]-dz))
            diff = ((desired - np.rad2deg(yaw) + 180) % 360) - 180
            quant = int(np.rint(diff/30))
            plans[f"{direction}{steps}_aim"] = moves + [2 if quant<0 else 3]*abs(quant)
    return plans


def projected_scores(depth, mask, plans):
    """Use only the source segmented surface, nominal commands and camera model."""
    valid = np.isfinite(depth) & (depth >= .5) & (depth <= 5)
    y, x = np.where(valid)
    z = depth[y,x]
    f = 320 / np.tan(np.deg2rad(79 / 2))
    pts = np.column_stack(((x-320)*z/f, (y-240)*z/f, z))
    source_mask = mask[y,x]
    scores = {}
    for name, sequence in plans.items():
        yaw, dx, dz = plan_pose(sequence)
        px, py, pz = (pts - [dx,0,dz]).T
        new_z = px*np.sin(yaw) + pz*np.cos(yaw)
        ix = np.where((new_z >= .5) & (new_z <= 5))[0]
        u = np.rint(320 + f*(px[ix]*np.cos(yaw)-pz[ix]*np.sin(yaw))/new_z[ix]).astype(int)
        v = np.rint(240 + f*py[ix]/new_z[ix]).astype(int)
        inside = (u>=0)&(u<640)&(v>=0)&(v<480)
        ix, pixels = ix[inside], (v[inside]*640 + u[inside])
        buf = np.full(480*640, np.inf)
        np.minimum.at(buf, pixels, new_z[ix])
        keep = source_mask[ix] & (buf[pixels]==new_z[ix])
        scores[name] = int(len(np.unique(pixels[keep])))
    return scores


def offline_metrics(semantic, mask, legal):
    n_mask = int(mask.sum())
    items = []
    for obj in legal:
        visible = semantic == obj
        count = int(visible.sum())
        intersection = int(np.count_nonzero(mask & visible))
        union = n_mask + count - intersection
        items.append(dict(instance=obj, pixels=count, mask_iou=intersection/union if union else 0.))
    return items


def snapshot(out, name, rgb, depth, mask):
    check(cv2.imwrite(str(out/(name+".png")), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), "PNG write failed")
    np.savez_compressed(out/(name+".npz"), depth=depth, predicted_mask=mask)


def run_trial(sim, ep, row, detector, out, legal, extended):
    agent = sim.get_agent(0)
    set_start(agent, ep)
    category = row["category"]
    directory = out/(row["scene"] + "_" + str(row["row_index"]))
    directory.mkdir()
    trial = dict(scene=row["scene"], row_index=row["row_index"], row_sha256=row["row_sha256"],
                 category=category, raw_episode_id=row["raw_episode_id"], source=row["source"],
                 prefix=[], branches={}, acquired=False)
    for turns in range(12):
        obs = sim.get_sensor_observations()
        rgb = rgb_only(obs)
        enc, boxes = detector.target_boxes(rgb, category)
        trial["prefix"].append(dict(right_turns=turns, target_boxes=boxes, rgb_sha256=sha(rgb.tobytes())))
        if boxes:
            break
        if turns != 11:
            agent.act(3)
    if not boxes:
        dump(directory/"result.json", trial)
        return trial
    return capture_cue(sim, trial, directory, row, detector, legal, extended, enc, boxes)


def capture_cue(sim, trial, directory, row, detector, legal, extended, enc, boxes, controls=None):
    category = row["category"]
    agent = sim.get_agent(0)
    obs = sim.get_sensor_observations()
    rgb = rgb_only(obs)
    trial["acquired"] = True
    base = agent.get_state()
    base_rgb = sha(rgb.tobytes())
    depth = obs["depth"].squeeze()
    mask = detector.mask(enc, boxes[0], depth.shape)
    plans = view_plans(depth, mask, extended)
    scores = projected_scores(depth, mask, plans)
    selected = min(plans, key=lambda k: (-scores[k], len(plans[k]), k))
    trial["source_mask_pixels"] = int(mask.sum())
    trial["frozen_ranks"] = dict(scores=scores, chosen=selected)
    dump(directory/"before_branches.json", dict(uid=row["row_sha256"], prefix=trial["prefix"],
        source_rgb_sha256=base_rgb, source_mask_sha256=sha(mask.tobytes()), frozen_ranks=trial["frozen_ranks"]))
    external = controls(depth, mask) if controls else {}
    for name, commands in {**plans, **external}.items():
        agent.set_state(base, True)
        check(sha(rgb_only(sim.get_sensor_observations()).tobytes()) == base_rgb, "RGB prefix restoration failed")
        motions = []
        for cmd in commands:
            old = agent.get_state().position.copy()
            collision = bool(agent.act(cmd))
            length = float(np.linalg.norm(agent.get_state().position-old))
            motions.append(dict(action=cmd, moved_m=length, collision=collision))
        end = sim.get_sensor_observations()
        frame = rgb_only(end)
        image_hash = sha(frame.tobytes())
        encoded, detections = detector.target_boxes(frame, category) if name != "stay" else (enc, boxes)
        labels = end["sem"].squeeze()
        masks = [detector.mask(encoded, b, labels.shape) for b in detections] if name != "stay" else [mask] + [
            detector.mask(encoded, b, labels.shape) for b in detections[1:]]
        top = masks[0] if masks else np.zeros(labels.shape, dtype=bool)
        snapshot(directory, name, frame, end["depth"].squeeze(), top)
        # Oracle labels are isolated after ranking and real native motion.
        records = [dict(**b, gt=offline_metrics(labels, m, legal)) for b,m in zip(detections, masks)]
        info = dict(commands=commands, motions=motions, achieved=all(
            s["action"]!=1 or abs(s["moved_m"]-.25)<.02 for s in motions), rgb_sha256=image_hash,
            body_world=agent.get_state().position.tolist(), depth_sha256=sha(end["depth"].tobytes()),
            detections=records, legal_pixels={str(n):int(np.sum(labels==n)) for n in legal})
        if name in external:
            trial.setdefault("controls", {})[name] = info
        else:
            trial["branches"][name] = info
    dump(directory/"result.json", trial)
    return trial


def main(args):
    man=json.loads(args.manifest.read_bytes())
    count=collections.Counter()
    trials=[]
    for row in man["pilot"]:
        if row["fold"]==args.fold and (args.per_category==0 or count[row["category"]]<args.per_category):
            trials.append(row)
            count[row["category"]]+=1
    check(set(count)==set(ALIASES), "Preselected sample missing categories")
    inventory={r["scene"]:r for r in man["inventory"] if r["fold"]==args.fold}
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out/"protocol.json", dict(manifest_sha256=sha(args.manifest.read_bytes()), samples=trials, folds=[args.fold],
        commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(), helper_wire_sha256=sha(Path(wire.__file__).read_bytes()),
        semantic_helper_sha256=sha(Path(sem.__file__).read_bytes()), native_version=hs.__version__, native_origin=hs.__file__,
        python=sys.executable,gpu_id=args.gpu,cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
        aliases=ALIASES, plans=PLANS, extended=args.extended, cutoff="first target box delivered by YOLO service, choose highest in frame",
        score="unique first-depth returns of the source MobileSAM mask projected at the planned pose",
        actuator="0.25m,30deg; native mesh, border 2cm on achieved forward length; native movements in all branches",
        controls="No Qwen/STOP/controller. GT evaluated only after frozen rankings."))
    service=Services(args)
    with (args.out/"outcomes.jsonl").open("x",buffering=1) as records:
        for scene in dict.fromkeys(row["scene"] for row in trials):
            asset=inventory[scene]
            rows=[r for r in trials if r["scene"]==scene]
            source=Path(rows[0]["source"])
            check(sha(source.read_bytes())==asset["source_sha256"],"Dataset hash disagrees")
            with gzip.open(source,"rt") as f:
                dataset=json.load(f)
            sim=None
            try:
                labels=sem.semantic_table(Path(asset["assets"]["semantic_labels"]["path"]))
                for r in rows:
                    if sim is not None and args.running_floor_mib and free_gpu_mib(args.gpu)<args.running_floor_mib:
                        sim.close()
                        sim=None
                    if sim is None:
                        wait_for_memory(args.gpu,args.start_free_mib)
                        sim=build_sim(asset,args.gpu)
                    ep=dataset["episodes"][r["row_index"]]
                    check(sha(json.dumps(ep,sort_keys=True).encode())==r["row_sha256"],"Wrong dataset row")
                    key=Path(ep["scene_id"]).name+"_"+r["category"]
                    goals=[g for g in dataset["goals_by_category"][key] if g.get("view_points")]
                    mapping=sem.goal_mapping(sim.semantic_scene,labels,goals,r["category"])
                    check(mapping["aligned"], "Runtime legal-instance mapping mismatch")
                    result=run_trial(sim,ep,r,service,args.out,[g["semantic_id"] for g in mapping["goals"]],args.extended)
                    records.write(json.dumps(result,allow_nan=False)+"\n")
                    print(scene,r["row_index"],r["category"],"trigger" if result["acquired"] else "zero",flush=True)
            finally:
                if sim is not None:
                    sim.close()
                del dataset
    dump(args.out/"complete.json",dict(n=len(trials),categories=count))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--gpu",type=int,default=3)
    parser.add_argument("--fold",choices=("fit","development"),default="fit")
    parser.add_argument("--extended",action="store_true",help="Also record the eight predeclared longer translations aimed at the source mask.")
    parser.add_argument("--start-free-mib",type=int,default=0,help="Wait without an EGL context unless physical GPU has this much headroom.")
    parser.add_argument("--running-floor-mib",type=int,default=0,help="Between episodes release the renderer when other workloads reduce free memory.")
    parser.add_argument("--per-category",type=int,default=1,help="0 selects all sealed fit pilot rows.")
    parser.add_argument("--yolo-port",type=int,default=17661)
    parser.add_argument("--sam-port",type=int,default=17662)
    args=parser.parse_args()
    runtime=json.loads((RESEARCH/"experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json").read_text())
    sys.path[:]=[str(DEPLOY),str(RESEARCH/"checkout/beliefmapnav_failure_research/scripts"),*filter(None,runtime["paths"])]
    import cv2
    import habitat_sim as hs
    import numpy as np
    import requests
    import probe_semantic_windows as sem
    from vlfm.vlm import server_wrapper as wire
    check(hs.__version__.split("+")[0]=="0.2.5", "Historical Habitat binary not loaded")
    cv2.setNumThreads(1)
    main(args)
