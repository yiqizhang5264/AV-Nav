"""Replay a recorded PointNav reset window and the first one-step blacklist release."""
import argparse
import ast
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace


MARGIN = 3e-6
PINNED = {
    "vlfm/policy/base_objectnav_policy.py": "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d",
    "vlfm/policy/habitat_policies.py": "b54171942fdcaf6e92cf9b40f54a89362bba38d13bfaf0db3eb7456978a859e5",
    "vlfm/policy/utils/pointnav_policy.py": "9d4a5d9db11032137cc16df9ebe2d2a2c9279414cd38d8c272c8ae999605056f",
    "vlfm/obs_transformers/utils.py": "bad47885b433ebeb5d6faf2cf519bc81ec46a7d072cc737d616a8f3615428903",
    "vlfm/utils/geometry_utils.py": "3e7e65ed108bcb58b42aa88c17caeb8e5723f27c1443617e568cd706a38c13ea",
}
WEIGHT = "ecb6f217fad7abed04dea5db36f1a88cf1d49e58943be4d283ba3de64c2ac2c2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def window(rows, t, treatment_goal):
    """Restrict to contiguous, single-call decisions since the last certain reset."""
    calls = []
    last = [0, 0]
    begin = None
    for k, r in enumerate(rows[:t+1]):
        if r["t"] != k:
            raise ValueError("Decision sequence changed")
        events = [e for e in r["events"] if e["kind"] == "pointnav"]
        networks = [e["action"] for e in r["events"] if e["kind"] == "pointnav_network"]
        if len(events) > 1:
            raise ValueError("Cannot order multiple local navigation calls")
        if not events:
            continue
        e = events[0]
        d = math.dist(e["goal"], last)
        if d > .1+MARGIN:
            begin = len(calls)
        elif abs(d-.1) <= MARGIN:
            # A later definite reset can still make the prefix eligible.
            begin = None
        calls.append(dict(t=k, goal=e["goal"], allow_stop=e["allow_stop"], prior=last,
                          delta_m=d, network=networks, mode=r["mode"]))
        last = e["goal"]
    if begin is None or not calls or calls[-1]["t"] != t:
        raise ValueError("No observable reset-anchored factual PointNav window")
    suffix = calls[begin:]
    if ([c["t"] for c in suffix] != list(range(suffix[0]["t"], t+1))
            or any(c["mode"] not in {"explore", "navigate"} or len(c["network"]) != 1 for c in suffix)):
        raise ValueError("Cannot rule out an unaudited recurrent update in this prefix")
    if math.dist(suffix[-1]["prior"], treatment_goal) <= .1+MARGIN:
        raise ValueError("Admitted target does not guarantee a fresh recurrent reset")
    return suffix


def render(root, arm, rows, steps, prior, selected, gpu):
    import numpy as np
    import habitat_sim as hs
    from habitat.sims.habitat_simulator.habitat_simulator import HabitatSimDepthSensor
    from habitat.tasks.nav.nav import HeadingSensor
    from habitat.utils.geometry_utils import quaternion_from_coeff, quaternion_rotate_vector
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    import probe_semantic_windows as sem
    from run_aa_sentinel import indexed

    row = dict(indexed(root, selected["uid"]), source_root=str(arm/"workspace"))
    flat, block = geo.extract_config(arm/"stderr.log")
    run = geo.settings(arm/"stderr.log")
    ep, mesh, goal_key, groups, dataset_sha = geo.episode_geometry(row, run)
    if (dataset_sha != selected["dataset_sha256"] or goal_key != selected["goals_key"]
            or block["extracted_block_sha256"] != prior["L_config_block_sha256"]
            or flat["habitat_baselines.rl.policy.obs_transforms"] != {}):
        raise ValueError("Different dataset, resolved configuration or observation transforms")
    specs, camera, tilt = sem.camera_and_actions(hs, flat)
    pre = "habitat.simulator.agents.main_agent.sim_sensors.depth_sensor."
    dep = {k[len(pre):]:v for k,v in flat.items() if k.startswith(pre)}
    for key in ("height","width","hfov","position","orientation","sensor_subtype","noise_model","noise_model_kwargs"):
        if dep[key] != camera[key]:
            raise ValueError(f"Depth/colour optical models differ at {key}")
    if dep["type"] != "HabitatSimDepthSensor" or not dep["normalize_depth"]:
        raise ValueError("Unsupported raw PointNav depth source")
    camera_dep = hs.CameraSensorSpec()
    camera_dep.uuid, camera_dep.sensor_type, camera_dep.sensor_subtype = "depth", hs.SensorType.DEPTH, hs.SensorSubType.PINHOLE
    camera_dep.resolution = [dep["height"],dep["width"]]
    camera_dep.position, camera_dep.orientation, camera_dep.hfov = dep["position"], dep["orientation"], dep["hfov"]
    cfg,_ = motion.create_config(hs,row,ep,mesh,run,flat)
    cfg.sim_cfg.create_renderer = cfg.sim_cfg.requires_textures = cfg.sim_cfg.load_semantic_mesh = True
    cfg.sim_cfg.gpu_device_id = gpu
    cfg.agents[0].sensor_specifications = [*specs,camera_dep]
    engine = hs.Simulator(hs.Configuration(cfg.sim_cfg,cfg.agents))
    depths = {}
    try:
        rgb, _, frames, poses, distance = sem.observe(hs,engine,ep,[r["action"] for r in rows],steps,
            np.concatenate([v for _,_,v in groups]),tilt,retain_depth=depths)
        endpoint = [distance(poses[-2]),distance(poses[-1])]
    finally:
        engine.close()
    if any(a is None or abs(a-b) > .01 for a,b in zip(endpoint,prior["L_expected_endpoint_pre_post_m"])):
        raise ValueError("Endpoint failed calibrated geometric replay")
    start = quaternion_from_coeff(ep["start_rotation"])
    sensor = SimpleNamespace(uuid="depth",min_depth_value=dep["min_depth"],max_depth_value=dep["max_depth"],
                             normalize_depth=dep["normalize_depth"])
    observations, checks = {}, []
    for t in steps:
        frame = frames[t]
        rgb_sha = hashlib.sha256(rgb[t].tobytes()).hexdigest()
        v, = [v for v in rows[t]["views"] if v["camera"] == 0]
        if rgb_sha != v.get("rgb_sha256"):
            raise ValueError(f"RGB bytes not certified at {t}")
        w,x,y,z = frame["body_rotation_wxyz"]
        body = quaternion_from_coeff([x,y,z,w])
        heading = float(HeadingSensor._quat_to_xy_heading(None,body.inverse()*start)[0])
        local = quaternion_rotate_vector(start.inverse(),np.array(frame["pre_xyz"],dtype=np.float32) -
                                        np.array(ep["start_position"],dtype=np.float32)).astype(np.float32)
        xy = np.array([-local[2],-local[0]])
        if (not np.allclose(xy,rows[t]["xy"],atol=2e-6,rtol=0)
                or not np.allclose([*xy,camera["position"][1]],v["camera_xyz"],atol=2e-6,rtol=0)
                or abs(local[1]-v["gps_body_height"]) > 2e-6):
            raise ValueError(f"Pose differs at step {t}")
        depth = HabitatSimDepthSensor.get_observation(sensor, {"depth": depths[t]})
        if depth.dtype != np.float32 or depth.shape != (*rgb[t].shape[:2],1) or not np.isfinite(depth).all():
            raise ValueError("Invalid normalized PointNav depth")
        observations[t] = dict(robot_xy=xy,robot_heading=heading,nav_depth=depth[None])
        checks.append(dict(t=t,xy=xy.tolist(),heading=heading,rgb_sha256=rgb_sha,
                           normalized_depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest()))
    return observations,checks,endpoint,flat


def original_method(work, torch, np):
    from vlfm.obs_transformers.utils import image_resize
    from vlfm.utils.geometry_utils import rho_theta

    path = work/"vlfm/policy/base_objectnav_policy.py"
    tree = ast.parse(path.read_bytes())
    method, = [n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name == "_pointnav"]
    tree.body = [method]
    scope = dict(torch=torch, np=np, Tensor=torch.Tensor, image_resize=image_resize, rho_theta=rho_theta)
    exec(compile(tree,str(path),"exec"),scope)
    return scope["_pointnav"]


def predict(arm, calls, treatment, observations, flat):
    import numpy as np
    import torch
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
    from build_episode_index import checksum

    work=arm/"workspace"
    prefix="habitat_baselines.rl.policy."
    weights=work/flat[prefix+"pointnav_policy_path"]
    if checksum(weights) != WEIGHT:
        raise ValueError("PointNav weight bytes changed")
    method = original_method(work,torch,np)
    wrapper = WrappedPointNavResNetPolicy(str(weights))
    buffers = {k:v.clone() for k,v in wrapper.policy.named_buffers()}
    if any(isinstance(m,torch.nn.Dropout) and m.training and m.p for m in wrapper.policy.modules()):
        raise ValueError("Active dropout prevents fixed-state reconstruction")
    state = SimpleNamespace(_pointnav_policy=wrapper, _last_goal=np.array(calls[0]["prior"]),
                            _depth_image_shape=tuple(flat[prefix+"depth_image_shape"]),
                            _pointnav_stop_radius=flat[prefix+"pointnav_stop_radius"], _policy_info={},
                            _stop_action=torch.tensor([[0]],device="cuda"))
    factual=[]
    for t,obs in observations.items():
        obs["nav_depth"]=torch.from_numpy(obs["nav_depth"]).cuda()
    def act(t, goal, stop):
        state._num_steps=t
        state._observations_cache=observations[t]
        with torch.inference_mode():
            return int(method(state,np.asarray(goal),stop=stop).item())
    for c in calls:
        a=act(c["t"], c["goal"], c["allow_stop"])
        factual.append(dict(t=c["t"],goal=c["goal"],reset_distance_m=c["delta_m"],action=a,
                            recorded=c["network"][0],rho_theta=state._policy_info["rho_theta"].tolist()))
    changed = [k for k,v in wrapper.policy.named_buffers() if not torch.equal(v,buffers[k])]
    result = dict(factual=factual, buffers_changed=changed, model_training=wrapper.policy.training,
                  weight_path=str(weights.resolve()), weight_sha256=WEIGHT,
                  device=torch.cuda.get_device_name(), torch_version=str(torch.__version__))
    if changed or any(r["action"] != r["recorded"] for r in factual):
        return dict(result,status="factual_control_or_static_network_state_failed",admitted_action=None)
    # Both the admitted goal and its precision perturbations cause the exact
    # original reset before inference, independently clearing hidden/prev-action.
    final=calls[-1]
    outcomes=[]
    for dx,dy in ((0,0),(-5e-7,-5e-7),(-5e-7,5e-7),(5e-7,-5e-7),(5e-7,5e-7)):
        state._last_goal=np.asarray(final["prior"])
        a=act(final["t"],np.asarray(treatment)+[dx,dy],True)
        outcomes.append(dict(offset_m=[dx,dy],action=a,rho_theta=state._policy_info["rho_theta"].tolist()))
    stable=len({o["action"] for o in outcomes})==1
    return dict(result,status="matched_control_and_reset_treatment" if stable else "sensitive_to_goal_rounding",
                admitted_goal=treatment, admitted_goal_change_m=math.dist(final["prior"],treatment),
                admitted_action=outcomes[0]["action"] if stable else None, tested_rounding_corners=outcomes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","arm","semantic_report","gate_report","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--sim-gpu",type=int,default=0)
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    arm=a.arm.resolve()
    work=arm/"workspace"
    hist=read(arm/"historical_runtime.json")
    sys.path[:]=[str(Path(__file__).resolve().parent),str(work),*[s for s in hist["paths"] if s]]
    from build_episode_index import checksum
    from audit_aa_candidate_sources import jsonl
    selected,prior=read(arm/"selected.json"),read(a.semantic_report)
    packages={}
    for name in ("numpy","torch","habitat","habitat_baselines","habitat_sim"):
        mod=importlib.import_module(name)
        if Path(mod.__file__).resolve()!=Path(selected["package_origins"][name]).resolve():
            raise ValueError(f"Wrong deployed package origin: {name}")
        packages[name]=str(Path(mod.__file__).resolve())
    for rel, digest in PINNED.items():
        if checksum(work/rel) != digest:
            raise ValueError(f"Wrong deployed source: {rel}")
    trace=arm/"observer.jsonl"
    records=list(jsonl(trace)); uid=selected["uid"]
    ep,=[e for e in read(a.gate_report)["episodes"] if e["uid"]==uid]
    if (prior["uid"]!=uid or records[0]["uid"]!=uid or checksum(trace)!=ep["trace_sha256"]
            or prior["source_trace_sha256"]!=ep["trace_sha256"]):
        raise ValueError("Trace, gate and RGB audit do not identify the same run")
    t=ep["first_eligible_step"]
    pair=ep["source_gate_pair"]
    if (pair["t"]!=t or pair["dispatch"]["leaf"]!="pointnav_allow_stop"
            or pair["dispatch"]["released_mode"]!="navigate"):
        raise ValueError("No verified far-navigation dispatcher")
    treatment=next(r["goal"] for r in ep["records"] if r["t"]==t)
    rows=records[1:]
    calls=window(rows,t,treatment)
    observations,checks,end,flat=render(a.root.resolve(),arm,rows,[c["t"] for c in calls],prior,selected,a.sim_gpu)
    result=predict(arm,calls,treatment,observations,flat)
    result.update(uid=uid,t=t,frame_checks=checks,replayed_endpoint_pre_post_m=end,
                  trace_sha256=ep["trace_sha256"],semantic_report_sha256=checksum(a.semantic_report),
                  gate_report_sha256=checksum(a.gate_report),sources_sha256=PINNED,
                  packages=packages,script_sha256=checksum(Path(__file__)),
                  depth_provenance="The depth buffer was re-rendered from the aligned RGB-D camera and converted "
                  "with Habitat-Lab's depth sensor. Historical nav_depth bytes were not archived.",
                  next_state_or_episode_outcome=None)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    print(uid,t,result["status"],result["admitted_action"],flush=True)


if __name__=="__main__":
    main()
