"""Paired native-action frontier navigation and visual observation diagnostic, not a policy run."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import habitat_sim as hs


CASES = [("p53SfW6mjZe:91", 317, [7.3177, -3.8177]),
         ("p53SfW6mjZe:50", 386, [7.05, -1.10])]


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def extract_frontiers(path, title):
    from panel_checks import circles
    from room_frontiers import nearby_room, red_rings

    im = cv2.imread(str(path))
    if im.shape[:2] != (1000, 7733):
        raise ValueError("Unexpected historical image panel layout")
    first, second, room = im[:,2333:3333], im[:,3383:4383], im[:,-1200:-200]
    p, a = circles(first)
    q, b = circles(second)
    if min(a, b) < .85 or np.linalg.norm(np.subtract(p, q)) > 1.5:
        raise ValueError("Frontier centre disagreement across panels")
    red = red_rings(second)
    others = [v for v in red_rings(first) if any(np.linalg.norm(np.subtract(v, w)) <= 1.5 for w in red)]
    rings = []
    for group, px in [("selected", p)] + [("other", o) for o in others]:
        xy = ((500 - np.asarray(px)[::-1] - .5) / 20).tolist()
        rings.append(dict(group=group, uv=list(map(int,px)), xy=xy, nearby_colour=nearby_room(room,px)))
    if np.max(np.abs(np.subtract(rings[0]["xy"], title))) > .026 or rings[0]["nearby_colour"] != 0:
        raise ValueError("Selected point inconsistent with original title/room")
    alternate, = [item for item in rings if item["group"] == "other" and item["nearby_colour"] == 7]
    return rings, dict(selected=list(title), alternative=alternate["xy"])


def world(ep, xy, y):
    _, qy, _, qw = ep["start_rotation"]
    yaw = 2 * math.atan2(qy,qw)
    lx, lz = -xy[1], -xy[0]
    dx = math.cos(yaw) * lx + math.sin(yaw) * lz
    dz = -math.sin(yaw) * lx + math.cos(yaw) * lz
    return np.array([ep["start_position"][0]+dx, y, ep["start_position"][2]+dz], dtype=np.float32)


def geodesic(pf, start, ends):
    path = hs.MultiGoalShortestPath()
    path.requested_start = np.asarray(start,dtype=np.float32)
    path.requested_ends = np.asarray(ends,dtype=np.float32)
    if not pf.find_path(path):
        return None
    return float(path.geodesic_distance)


def inspect(root, uid, t, title, idx, reference, out):
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from replay_full_opportunities import check_start, run_config
    from restore_native_sensor_snapshot import apply

    row = idx[uid]
    actions = geo.read_actions(row)
    source_dir = Path(row["image_dir"])
    source = source_dir/f"{t}.jpg"
    rings, aims = extract_frontiers(source, title)
    run, flat, cfg_info = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep, mesh, key, groups, dataset_hash = geo.episode_geometry(row, run)
    goals = [g for g in geo.load_dataset(Path(row["dataset_file"]))[0]["goals_by_category"][key] if g["view_points"]]
    views = np.concatenate([g[2] for g in groups])
    specs, cam, tilt = sem.camera_and_actions(hs,flat)
    cfg, _ = motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = 0
    cfg.agents[0].sensor_specifications = specs
    table = sem.semantic_table(mesh.with_name(mesh.name.replace(".basis.navmesh", ".semantic.txt")))
    eng = hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    ag, pf = eng.get_agent(0), eng.pathfinder
    result = dict(uid=uid,t=t,source=str(source),source_sha256=geo.checksum(source),
                  dataset_sha256=dataset_hash,policy_sha256=row["policy_sha256"],config=cfg_info,
                  navmesh=str(mesh),action_sha=digest(np.asarray(actions,dtype=np.uint8)),
                  prefix_sha=digest(np.asarray(actions[:t],dtype=np.uint8)),rings=rings,title_xy=title,
                  budget=len(actions)-t, arms={}, camera=cam)
    try:
        mapping = sem.goal_mapping(eng.semantic_scene,table,goals,row["target_category"])
        if not mapping["aligned"]:
            raise ValueError("Dataset IDs and runtime semantic instances differ")
        ids = [g["semantic_id"] for g in mapping["goals"]]
        result["goals"] = mapping["goals"]
        source_steps = [t-2,t-1,t]
        originals = {k:sem.archived_panel(cv2,source_dir/f"{k}.jpg",cam) for k in source_steps}
        roots = []
        for name in ["historical","selected","alternative"]:
            if max(check_start(eng,ep)) > 1e-5:
                raise ValueError("Failed native episode initialisation")
            rendered = {}
            for j in range(t+1):
                if j in source_steps:
                    rendered[j] = eng.get_sensor_observations()["rgb"][:,:,:3].copy()
                if j < t:
                    apply(ag, actions[j], tilt)
            position = ag.get_state().position
            onset = eng.get_sensor_observations()
            roots.append((position.tolist(),digest(onset["rgb"]),digest(onset["semantic"])))
            if name == "historical":
                result["root_xyz"] = position.tolist()
                result["photo"] = sem.compare_window(cv2,source_steps,originals,rendered)[t]
                result["root_rgb_sha"] = roots[-1][1]
                result["root_labels_sha"] = roots[-1][2]
            arm = dict(steps=[],visits=[],geodesic_oracle=name!="historical")
            aim = None
            if name in aims:
                requested = world(ep,aims[name],position[1])
                aim = pf.snap_point(requested)
                if not np.isfinite(aim).all():
                    raise ValueError("Cannot snap underlying map coordinate")
                approach = geodesic(pf,position,[aim])
                arm.update(policy_xy=aims[name],requested_xyz=requested.tolist(),snapped_xyz=aim.tolist(),
                           snap_m=float(np.linalg.norm(aim-requested)), route_length_m=approach,
                           route_goal_to_legal_m=geodesic(pf,aim,views))
                follower = hs.GreedyGeodesicFollower(pf, ag, .25, stop_key=0)
            frames, arrival, ended = [], None, None
            limit = len(actions)-t
            for k in range(limit+1):
                pos = ag.get_state().position
                obs = eng.get_sensor_observations()
                lab = obs["semantic"]
                if k == 0 or k % 12 == 0 or k == limit:
                    samples = out/"route_frames"
                    samples.mkdir(exist_ok=True)
                    stem = f"{uid.replace(':','_')}_{name}_{k:03d}.jpg"
                    image = cv2.cvtColor(obs["rgb"][:,:,:3],cv2.COLOR_RGB2BGR)
                    if not cv2.imwrite(str(samples/stem),image):
                        raise IOError("Saving route snapshot")
                pix = {}
                boxes = {}
                for sid in ids:
                    y,x = np.nonzero(lab==sid)
                    if len(x):
                        pix[sid] = len(x)
                        boxes[sid] = [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
                legal = geodesic(pf,pos,views)
                m = dict(k=k,xyz=pos.tolist(),legal_m=legal,pixels=sum(pix.values()),instance_px=pix)
                if name=="historical" and abs(legal-reference["cached_distance_trace_m"][t+k]) > .01:
                    raise ValueError(f"Original trajectory failed native geodesic check: {t+k}")
                if aim is not None:
                    m["aim_m"] = geodesic(pf,pos,[aim])
                if pix:
                    fkey=f"{uid.replace(':','_')}_{name}_{k:03d}"
                    files=out/"positive_frames"
                    files.mkdir(exist_ok=True)
                    if not cv2.imwrite(str(files/(fkey+".png")),cv2.cvtColor(obs["rgb"][:,:,:3],cv2.COLOR_RGB2BGR)):
                        raise IOError(fkey)
                    m.update(image=fkey+".png",truth_boxes=boxes)
                if k == limit:
                    cmd = None
                    ended = "available_budget"
                elif name == "historical":
                    cmd = actions[t+k]
                elif arrival is None:
                    try:
                        cmd = follower.next_action_along(aim)
                    except hs.errors.GreedyFollowerError:
                        cmd, ended = None, "unexecutable_geodesic"
                    if cmd == 0:
                        arrival = k
                        cmd = 2
                elif k-arrival < 11:
                    cmd = 2
                else:
                    ended, cmd = "frontier_reached_and_inspected", None
                if arrival is not None and k>=arrival or k==0:
                    v, counts = np.unique(lab,return_counts=True)
                    regions, objects = {}, {}
                    for sid,n in zip(v,counts):
                        item = table.get(int(sid))
                        if item:
                            reg, cat = str(item["region"]),item["category"]
                            regions[reg]=regions.get(reg,0)+int(n)
                            objects[cat]=objects.get(cat,0)+int(n)
                    arm["visits"].append(dict(k=k,region_pixels=regions,category_pixels=objects))
                    # Contact sheet is server-only raw evidence for reviewing the endpoint.
                    if arrival is not None:
                        frames.append(cv2.resize(cv2.cvtColor(obs["rgb"][:,:,:3],cv2.COLOR_RGB2BGR),(240,180)))
                m["action"] = cmd
                arm["steps"].append(m)
                if cmd is None:
                    break
                apply(ag,cmd,tilt)
            if frames and len(frames)==12:
                montage = np.vstack([np.hstack(frames[i:i+4]) for i in (0,4,8)])
                if not cv2.imwrite(str(out/f"{uid.replace(':','_')}_{name}_arrival.jpg"),montage):
                    raise IOError("Writing arrival contacts")
            seq = arm["steps"]
            arm.update(arrival=arrival,ended=ended,first_positive=next((s["k"] for s in seq if s["pixels"]),None),
                       max_pixels=max(s["pixels"] for s in seq),min_legal_m=min(s["legal_m"] for s in seq),
                       path_length_m=sum(float(np.linalg.norm(np.subtract(b["xyz"],a["xyz"]))) for a,b in zip(seq,seq[1:])))
            result["arms"][name]=arm
        if not all(v==roots[0] for v in roots):
            raise ValueError("Native prefixes disagree between branches")
        result["identical_prefixes"]=True
        result["historical_final_distance_error_m"]=abs(result["arms"]["historical"]["steps"][-1]["legal_m"]-
            float(json.loads(row["metrics_json"])["distance_to_goal"]))
        return result
    finally:
        eng.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    sys.path[:0]=[str(a.root/"scripts"),str(a.root/"named_review_20261207/scripts")]
    import probe_action_geometry as geo
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.root/"data/episode_master_index.csv").open() as f:
        idx={r["episode_uid"]:r for r in csv.DictReader(f)}
    native={}
    with (a.root/"diagnostics/full_opportunities_01/episodes.jsonl").open() as f:
        for line in f:
            row=json.loads(line)
            if row["episode_uid"] in {u for u,t,title in CASES}:
                native[row["episode_uid"]]=row
    for uid,t,title in CASES:
        data=inspect(a.root,uid,t,title,idx,native[uid],a.out)
        data["environment"]=dict(python=sys.executable,hs=hs.__version__,cv=cv2.__version__,
                                 cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),script_sha=geo.checksum(Path(__file__)))
        with (a.out/(uid.replace(":","_")+".json")).open("x") as f:
            json.dump(data,f,indent=1,allow_nan=False)
        print(uid,[(k,v["arrival"],v["max_pixels"],v["min_legal_m"]) for k,v in data["arms"].items()],flush=True)


if __name__=="__main__":
    main()
