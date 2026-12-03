"""Restore the actual post-lookup original decision twice before handing its untouched action to Habitat."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

import aa_observer as aa
import closed_loop_gate as gate
import closed_loop_prefix as fp
from build_episode_index import checksum
from run_aa_sentinel import write_json


class ProbeFinished(Exception):
    pass


def native_tail(module):
    path = Path(module.__file__)
    if checksum(path) != aa.DIGESTS[aa.POLICY]:
        raise ValueError("The deployed policy bytes changed")
    tree = ast.parse(path.read_bytes())
    act, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "act")
    body = [s for s in act.body if 280 <= s.lineno <= 506]
    if [(s.lineno, s.end_lineno) for s in body] != [(280,329),(333,346),(347,506)]:
        raise ValueError("The original dispatch boundary moved")
    f = ast.parse("def resume(self, observations, masks, robot_xy, robot_px, x, y, goal):\n    pass").body[0]
    f.body = body + [ast.parse("return pointnav_action, goal").body[0]]
    target = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[f], type_ignores=[])), str(path), "exec"), module.__dict__, target)
    return target["resume"]


def cpu(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.array(x, copy=True)


class Draws:
    """Reconstruct CuPy's opaque stream from seed and actual past calls, validating every past output."""
    def __init__(self):
        import cupy as cp
        self.cp = cp
        self.original = cp.random.random
        self.log = []
        def sample(*args, **kwargs):
            if len(args) != 1 or kwargs:
                raise ValueError("Unexpected CuPy random signature")
            value = self.original(*args)
            self.log.append((args[0], fp.array_digest(value.get())))
            return value
        cp.random.random = sample

    def restore(self, prefix):
        rng = self.cp.random.RandomState(seed=int(os.environ["CUPY_SEED"]))
        for shape, digest in prefix:
            if fp.array_digest(rng.random_sample(shape).get()) != digest:
                raise ValueError("CuPy prefix cannot be regenerated exactly")
        self.cp.random.set_random_state(rng)
        self.log = list(prefix)


class DecisionState:
    """Writable dispatcher state. Voxel payload and model weights stay resident in this worker."""
    def __init__(self, policy, draws):
        import torch
        p = policy
        self.draw_prefix = list(draws.log)
        self.python_rng = random.getstate()
        self.numpy_rng = np.random.get_state()
        self.torch_rng = torch.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state()
        self.env_debug = os.environ.get("DEBUG_INFO")
        point = p._pointnav_policy
        self.data = copy.deepcopy(dict(
            policy=fp._public_fields(p, fp.SPECIAL),
            info=p._policy_info, cache=p._observations_cache, objects=vars(p._object_map),
            floor_index=next(i for i, f in enumerate(p._obstacle_map_list) if f is p._obstacle_map),
            floors=[fp._public_fields(f) for f in p._obstacle_map_list],
            value=fp._public_fields(p._value_map, {"_obstacle_map"}),
            planner=fp._public_fields(p.path_planner), acyclic=p._acyclic_enforcer.history,
            compute_count=p.slam.point_state.compute_count,
            hidden=point.pointnav_test_recurrent_hidden_states, previous=point.pointnav_prev_actions))

    def load(self, p, draws, native_rng=None):
        import torch
        d = copy.deepcopy(self.data)
        for key,value in d["policy"].items():
            setattr(p,key,value)
        p._policy_info, p._observations_cache = d["info"],d["cache"]
        vars(p._object_map).update(d["objects"])
        for floor,data in zip(p._obstacle_map_list,d["floors"]):
            vars(floor).update(data)
        p._obstacle_map = p._obstacle_map_list[d["floor_index"]]
        vars(p._value_map).update(d["value"])
        vars(p.path_planner).update(d["planner"])
        p._acyclic_enforcer.history.clear()
        p._acyclic_enforcer.history.update(d["acyclic"])
        p.slam.point_state.compute_count = d["compute_count"]
        p._pointnav_policy.pointnav_test_recurrent_hidden_states = d["hidden"]
        p._pointnav_policy.pointnav_prev_actions = d["previous"]
        if self.env_debug is None:
            os.environ.pop("DEBUG_INFO",None)
        else:
            os.environ["DEBUG_INFO"] = self.env_debug
        if native_rng is None:
            draws.restore(self.draw_prefix)
        else:
            draws.cp.random.set_random_state(native_rng)
            draws.log = list(self.draw_prefix)
        random.setstate(self.python_rng)
        np.random.set_state(self.numpy_rng)
        torch.set_rng_state(self.torch_rng)
        torch.cuda.set_rng_state(self.cuda_rng)


def differences(a,b):
    return sorted(k for k in set(a)|set(b) if a.get(k) != b.get(k))


class Recorder(gate.Recorder):
    def __init__(self, directory, uid, max_steps):
        super().__init__(directory/"observer.jsonl",uid,directory/"gate.jsonl",directory/"prefix.jsonl","control")
        self.directory = directory
        self.limit = max_steps
        self.draws = None
        self.state = None
        self.replaying = False
        self.records = None
        self.outcome = None
        self.calls = []

    def signature(self,p,inputs):
        state = self.prefix._state(p,True)
        state.update({"frame/"+k:fp.value_digest(x) for k,x in inputs.items()})
        state["diag/policy_info"] = fp.value_digest(p._policy_info)
        state["rng/cupy_consumed"] = fp.value_digest(self.draws.log)
        return state

    def release(self,p,v):
        result = super().release(p,v)
        if self.gate.first == self.step["t"] and self.state is None:
            self.draw_prefix = list(self.draws.log)
            self.inputs = {k:v[k] for k in ("observations","masks","robot_xy","robot_px","x","y","goal")}
            self.state = DecisionState(p,self.draws)
            self.pre = self.signature(p,self.inputs)
            self.tail = native_tail(sys.modules[aa.POLICY])
            self.activate_solver(p)
            self.calls = []
        return result

    def activate_solver(self,p):
        # PrefixRecorder has stopped observing after the registered gate. Keep its original delegate.
        f = p.path_planner.infer
        def infer(*args,**kwargs):
            input_hash = fp.value_digest([args,kwargs])
            output = f(*args,**kwargs)
            self.calls.append(["solver",input_hash,fp.value_digest(output)])
            return output
        p.path_planner.infer = infer

    def pointnav(self,marker,p,v):
        wrapper=p._pointnav_policy
        if marker=="pointnav":
            self.calls.append(["pointnav",fp.value_digest([v["goal"],v["stop"]])])
            if self.replaying or not (139 <= p._num_steps <= 145 or self.state is not None):
                return
            self.pn = dict(nav_depth=cpu(p._observations_cache["nav_depth"]),robot_xy=cpu(p._observations_cache["robot_xy"]),
                robot_heading=cpu(p._observations_cache["robot_heading"]),last_goal=cpu(p._last_goal),goal=cpu(v["goal"]),
                allow_stop=cpu(v["stop"]),num_steps=cpu(p._num_steps),hidden=cpu(wrapper.pointnav_test_recurrent_hidden_states),
                previous_action=cpu(wrapper.pointnav_prev_actions))
        elif marker=="pointnav_network":
            self.calls.append(["network",int(v["action"].item())])
            if not self.replaying and hasattr(self,"pn"):
                self.pn.update(observed_action=cpu(v["action"]),observed_hidden=cpu(wrapper.pointnav_test_recurrent_hidden_states),
                               observed_previous_action=cpu(wrapper.pointnav_prev_actions),observed_last_goal=cpu(p._last_goal))
                with (self.directory/f"pointnav_{p._num_steps}.npz").open("xb") as f:
                    np.savez_compressed(f,**self.pn)
                del self.pn

    def run_repeats(self,p,v):
        ref_inputs = dict(self.inputs,goal=v["goal"])
        original_post = self.signature(p,ref_inputs)
        original = {"action":int(v["action_numpy"]),"mode":p.mode,"calls":list(self.calls)}
        saved = DecisionState(p,self.draws)
        ref_rng = self.draws.cp.random.get_random_state()
        results = []
        self.replaying = True
        try:
            for i in range(2):
                self.state.load(p,self.draws)
                before = self.signature(p,self.inputs)
                self.calls = []
                action,goal = self.tail(p,**self.inputs)
                after = self.signature(p,dict(self.inputs,goal=goal))
                replay = dict(action=int(action.item()),mode=p.mode,calls=self.calls)
                results.append(dict(copy=i+1,pre_differences=differences(self.pre,before),
                                    post_differences=differences(original_post,after),control_output=replay,
                                    control_matches_uninterrupted=replay==original,pre=before,post=after))
            saved.load(p,self.draws,native_rng=ref_rng)
            returned = self.signature(p,ref_inputs)
        finally:
            self.replaying = False
        gaps=sorted(self.prefix.gaps)
        self.outcome = dict(uid=self.header["uid"],t=int(p._num_steps),reference=original,reference_pre=self.pre,
            reference_post=original_post,copies=results,reference_resume_differences=differences(original_post,returned),
            capture_gaps=gaps,prior_cupy_draws=len(self.draw_prefix),native_cupy_draws_in_decision=len(saved.draw_prefix)-len(self.draw_prefix),
            all_equal=not gaps and returned==original_post and all(not r["pre_differences"] and not r["post_differences"]
              and r["control_matches_uninterrupted"] for r in results))
        write_json(self.directory/"decision_restores.json",self.outcome)

    def call(self,marker,p,v):
        if marker in ("pointnav","pointnav_network"):
            self.pointnav(marker,p,v)
        if self.replaying:
            return
        if marker=="begin":
            if self.draws is None:
                self.draws=Draws()
            if self.outcome is not None or p._num_steps >= self.limit:
                write_json(self.directory/"diagnostic_end.json",dict(next_decision=int(p._num_steps),
                    gate=self.gate.first,prior_actions=len(self.completed),returned_observation_sha256=fp.value_digest(v["observations"]),
                    new_robot_xy=aa.vec(p._observations_cache["robot_xy"]),status="gate_tested" if self.outcome else "no_gate_within_limit"))
                raise ProbeFinished()
        if marker=="action" and self.state is not None and self.outcome is None:
            self.run_repeats(p,v)
        super().call(marker,p,v)


def install(directory,uid,limit):
    rec=Recorder(directory,uid,limit)
    sys.meta_path.insert(0,gate.Loader(rec))
    return rec

