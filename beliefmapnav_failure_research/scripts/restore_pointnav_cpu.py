"""Restore one captured deployed PointNav transition in independent CPU processes."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from build_episode_index import checksum
from replay_blacklist_pointnav import PINNED, WEIGHT


def cpu_method(path, torch, np):
    from vlfm.obs_transformers.utils import image_resize
    from vlfm.utils.geometry_utils import rho_theta

    if checksum(path) != PINNED["vlfm/policy/base_objectnav_policy.py"]:
        raise ValueError("Unrecognized deployed method")
    tree = ast.parse(path.read_bytes())
    method, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_pointnav"]
    tree.body = [method]
    sites = [k for n in ast.walk(method) if isinstance(n, ast.Call) for k in n.keywords
             if k.arg == "device" and isinstance(k.value, ast.Constant) and k.value.value == "cuda"]
    if len(sites) != 2:
        raise ValueError("CPU placement adapter requires the two original CUDA allocations")
    for keyword in sites:
        keyword.value.value = "cpu"
    scope = dict(torch=torch, np=np, Tensor=torch.Tensor, image_resize=image_resize, rho_theta=rho_theta)
    exec(compile(tree, str(path), "exec"), scope)
    return scope["_pointnav"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def worker(args):
    import importlib
    work = args.reference_arm / "workspace"
    history = read_json(args.reference_arm / "historical_runtime.json")
    sys.path[:] = [str(Path(__file__).resolve().parent), str(work), *[p for p in history["paths"] if p]]
    for name in ("numpy", "torch", "habitat", "habitat_baselines"):
        if Path(importlib.import_module(name).__file__).resolve() != Path(history["origins"][name]).resolve():
            raise ValueError("Runtime package differs: " + name)
    import numpy as np
    import torch
    from closed_loop_prefix import array_digest
    from runtime_summary import extract_config
    from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(100)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA must be hidden for CPU-only restore")
    for rel, digest in PINNED.items():
        if checksum(work / rel) != digest:
            raise ValueError("Source changed: " + rel)
    flat, cfg = extract_config(args.reference_arm / "stderr.log")
    prefix = "habitat_baselines.rl.policy."
    weights = work / flat[prefix + "pointnav_policy_path"]
    if checksum(weights) != WEIGHT:
        raise ValueError("PointNav weights differ")
    actual_weight = str(weights.resolve())
    wrapper = WrappedPointNavResNetPolicy(actual_weight, device="cpu")
    method = cpu_method(work / "vlfm/policy/base_objectnav_policy.py", torch, np)
    if any(isinstance(m, torch.nn.Dropout) and m.training and m.p for m in wrapper.policy.modules()):
        raise ValueError("Unexpected active dropout")
    def tensor_array(t):
        return t.detach().cpu().numpy().copy()

    buffers = {k: array_digest(tensor_array(t)) for k, t in wrapper.policy.named_buffers()}
    captures = []
    for path in args.capsule:
        with np.load(path, allow_pickle=False) as f:
            c = {k: f[k] for k in f.files}
        hidden = c["hidden"]
        previous = c["previous_action"]
        if hidden.shape != tuple(wrapper.pointnav_test_recurrent_hidden_states.shape) or previous.shape != tuple(wrapper.pointnav_prev_actions.shape):
            raise ValueError("Captured recurrent tensor shapes differ from deployed network")
        for k in ("nav_depth", "hidden", "observed_hidden", "robot_xy", "robot_heading", "last_goal", "goal"):
            if not np.isfinite(c[k]).all():
                raise ValueError("Non-finite state: " + k)
        if c["nav_depth"].dtype != np.float32 or c["nav_depth"].ndim != 4 or c["nav_depth"].shape[0] != 1 or c["nav_depth"].shape[-1] != 1:
            raise ValueError("Expected the deployed batched float32 depth")
        if np.min(c["nav_depth"]) < 0 or np.max(c["nav_depth"]) > 1:
            raise ValueError("Depth outside the configured normalization")
        if hidden.dtype != np.float32 or previous.dtype != np.int64:
            raise ValueError("Unexpected captured hidden or previous-action dtype")
        conditions = {}
        for name in ("intact", "zero_hidden", "zero_previous"):
            wrapper.pointnav_test_recurrent_hidden_states = torch.from_numpy(
                np.zeros_like(hidden) if name == "zero_hidden" else hidden.copy())
            wrapper.pointnav_prev_actions = torch.from_numpy(
                np.zeros_like(previous) if name == "zero_previous" else previous.copy())
            state = SimpleNamespace(_pointnav_policy=wrapper, _last_goal=c["last_goal"].copy(),
                                    _depth_image_shape=tuple(flat[prefix+"depth_image_shape"]),
                                    _pointnav_stop_radius=flat[prefix+"pointnav_stop_radius"],
                                    _policy_info={}, _num_steps=int(c["num_steps"].item()),
                                    _stop_action=torch.tensor([[0]]), _called_stop=False,
                                    _observations_cache={"robot_xy":c["robot_xy"].copy(),
                                          "robot_heading":c["robot_heading"].item(),
                                          "nav_depth":torch.from_numpy(c["nav_depth"].copy())})
            with torch.inference_mode():
                output = method(state, c["goal"].copy(), stop=bool(c["allow_stop"].item()))
            after = tensor_array(wrapper.pointnav_test_recurrent_hidden_states)
            prev = tensor_array(wrapper.pointnav_prev_actions)
            gap = after.astype(np.float64) - c["observed_hidden"].astype(np.float64)
            conditions[name] = dict(action=int(output.item()), hidden_sha256=array_digest(after),
                       previous_action_sha256=array_digest(prev), last_goal_sha256=array_digest(state._last_goal),
                       rho_theta=state._policy_info["rho_theta"].tolist(), called_stop=state._called_stop,
                       matches_live_action=(int(output.item())==int(c["observed_action"].item())),
                       prev_matches_live=np.array_equal(prev,c["observed_previous_action"]),
                       last_goal_matches_live=np.array_equal(state._last_goal,c["observed_last_goal"]),
                       hidden_matches_live=np.array_equal(after,c["observed_hidden"]),
                       hidden_max_abs_vs_live=float(abs(gap).max()), hidden_rmse_vs_live=float(np.mean(gap**2)**.5))
            if name=="intact":
                intact=after.copy()
            else:
                conditions[name]["hidden_max_abs_vs_intact"]=float(abs(after-intact).max())
        record=dict(t=int(c["num_steps"].item()), file=path.name, file_sha256=checksum(path),
                    input_sha256={k:array_digest(c[k]) for k in ("hidden","previous_action","last_goal","goal","nav_depth","robot_xy","robot_heading")},
                    observed_hidden_sha256=array_digest(c["observed_hidden"]),
                    actual_action=int(c["observed_action"].item()), reset_delta_m=float(np.linalg.norm(c["goal"]-c["last_goal"])),
                    original_previous_action=int(previous.item()), original_nonzero_hidden=int(np.count_nonzero(hidden)),
                    no_network_reset=np.linalg.norm(c["goal"]-c["last_goal"]).item() <= .1, results=conditions)
        record["normalized_depth_bytes_sha256"] = hashlib.sha256(np.ascontiguousarray(c["nav_depth"]).tobytes()).hexdigest()
        record["robot_xy"] = c["robot_xy"].tolist()
        record["robot_heading"] = c["robot_heading"].item()
        captures.append(record)
    after_buffers={k:array_digest(tensor_array(t)) for k,t in wrapper.policy.named_buffers()}
    if buffers != after_buffers:
        raise ValueError("Model buffers changed during replay")
    return dict(captures=captures,weights_sha256=WEIGHT,source_sha256=PINNED,
                config_sha256=cfg["extracted_block_sha256"],device="cpu",torch=str(torch.__version__),
                model_training=wrapper.policy.training,threads=torch.get_num_threads())


def historical_inputs(prefix, pn, uid, records):
    with prefix.open(encoding="utf8") as stream:
        header=json.loads(next(stream))
        if header["uid"]!=uid or header["phase"]!="header":
            raise ValueError("Historical prefix UID differs")
        states={(r["t"],r["phase"]):r["groups"] for r in map(json.loads,stream) if "groups" in r}
    old=read_json(pn)
    if old["uid"]!=uid or old["weight_sha256"]!=WEIGHT:
        raise ValueError("Historical depth or weights belong to another probe")
    frames={r["t"]:r for r in old["frame_checks"]}
    comparison=[]
    for capture in records:
        t=capture["t"]
        phase="branch" if (t,"branch") in states else "begin"
        state=states.get((t,phase),{})
        fields={k:(state[s]==capture["input_sha256"][k] if s in state else None)
                for k,s in (("hidden","pointnav/hidden"),("previous_action","pointnav/previous_action"),
                            ("last_goal","policy/_last_goal"))}
        frame=frames.get(t)
        fields["normalized_depth_vs_previous_rerender"]=None if frame is None else (
                   capture["normalized_depth_bytes_sha256"]==frame["normalized_depth_sha256"])
        fields["robot_xy_vs_previous_rerender"]=None if frame is None else capture["robot_xy"]==frame["xy"]
        fields["heading_vs_previous_rerender"]=None if frame is None else capture["robot_heading"]==frame["heading"]
        comparison.append(dict(t=t,phase=phase if state else None,comparisons=fields))
    return dict(rows=comparison,prefix_sha256=checksum(prefix),earlier_depth_report_sha256=checksum(pn),
                meaning="Hidden, previous action, last goal are historical pre-act digests; branch supersedes begin "
                        "where present. Depth, XY and heading are linked to four previously calibrated re-rendered frames.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("reference_arm", "out"):
        p.add_argument(key,type=Path)
    p.add_argument("--capsule",type=Path,action="append",required=True)
    p.add_argument("--reference-prefix",type=Path)
    p.add_argument("--previous-depth-report",type=Path)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.worker:
        result=worker(args)
    else:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                 MKL_NUM_THREADS="1",TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",PYTHONHASHSEED="100")
        with TemporaryDirectory() as tmp:
            copies=[]
            for i in (0,1):
                out=Path(tmp)/f"worker{i}.json"
                cmd=[sys.executable,str(Path(__file__).resolve()),str(args.reference_arm.resolve()),str(out),"--worker"]
                for path in args.capsule:
                    cmd.extend(["--capsule",str(path.resolve())])
                subprocess.run(cmd,env=env,check=True)
                copies.append(read_json(out))
        result=dict(independent_processes=2,worker_outputs_identical=copies[0]==copies[1],
                    worker=copies[0],second_if_different=copies[1] if copies[0]!=copies[1] else None,
                    source=checksum(Path(__file__)),reference_arm=str(args.reference_arm.resolve()),
                    captures=[str(p.resolve()) for p in args.capsule],
                    scope="Restores the live local PointNav transition, using the pinned model with CPU placement. "
                          "Same-CPU replication and equality to the live GPU response are assessed separately. "
                          "The test starts at _pointnav; perception, global planning and simulator state are outside its boundary.")
    if not args.worker:
        if bool(args.reference_prefix)!=bool(args.previous_depth_report):
            raise ValueError("Supply both the historical prefix and earlier calibrated depth audit")
        if args.reference_prefix:
            uid=read_json(args.reference_arm/"selected.json")["uid"]
            result["historical_inputs"]=historical_inputs(args.reference_prefix,args.previous_depth_report,uid,
                                                        result["worker"]["captures"])
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    if not args.worker:
        print("Two independent CPU worker results match:", result["worker_outputs_identical"])
        return 0 if result["worker_outputs_identical"] else 2


if __name__=="__main__":
    raise SystemExit(main())
