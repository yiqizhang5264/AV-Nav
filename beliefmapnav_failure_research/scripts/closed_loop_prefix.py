"""Fingerprint the observed policy prefix up to, and immediately before, the branch."""
import argparse
from collections import deque
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import sys

import numpy as np


SCHEMA = 1
LIMITATIONS = [
    "Physics and external service private states are outside the policy process; compare actual observations and returned policy inputs.",
    "CuPy cuRAND opaque native state is not serialized. Track actual random() outputs used by deployed SA and the launch seed.",
    "Active voxel geometry and embedding bank are audited in depth at the branch; per-step checks include active semantic associations, flags, maps and histories.",
    "Model weights, code, config and episode identity must also match the independent run manifests.",
    "A no-trigger footer requires external confirmation of normal terminal evaluation.",
]
# Visualization and transport objects do not participate in this policy's state transitions.
SKIP = {"_traj_vis", "result_path", "start_time", "task_num", "ymal_path", "_policy_info",
        "_each_step_rgb", "_each_step_rgb_phash", "frontier_visualization_info",
        "_object_detector", "_coco_object_detector", "_mobile_sam", "openai_client", "gpt_client",
        "red_sem_pred", "_itm", "encoder", "clip_model", "sam2_model", "vis_processors", "text_processors",
        "infer",  # instance override installed solely to hash the original SA inputs and return
        "control_thread", "monitor_thread", "export_path", "_vis_reduce_fn",
        "_modules", "_parameters", "_buffers", "_non_persistent_buffers_set"}
LARGE = {"world", "conf_hash_map", "hash_scale_score", "embedding_book", "count", "emb_keys"}
SPECIAL = {"_observations_cache", "_obstacle_map", "_obstacle_map_list", "_object_map",
           "_pointnav_policy", "_value_map", "_acyclic_enforcer", "slam", "path_planner"}


def _json(x):
    return json.dumps(x, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()


def blob(x):
    return hashlib.sha256(x).hexdigest()


def type_name(x):
    return type(x).__module__ + "." + type(x).__qualname__


def array_digest(a):
    a = np.asarray(a)
    if a.dtype.hasobject:
        raise TypeError("Object array requires field-specific encoding")
    head = _json((a.dtype.str, list(a.shape)))
    h = hashlib.sha256(head)
    h.update(b"\0")
    if a.size:
        h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()


def as_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if type_name(x).startswith("cupy."):
        return x.get()
    if type_name(x).startswith("open3d."):
        return x.cpu().numpy()
    return x.detach().cpu().numpy()


def _public_fields(obj, omit=()):
    return {k: v for k, v in vars(obj).items() if k not in SKIP and k not in omit
            and not k.endswith("_hooks") and "_hook" not in k}


def value_digest(value):
    """Canonical typed hashes. Never serialize arbitrary repr or process pointers."""
    if value is None or isinstance(value, (bool, int, str)):
        return blob(_json([type_name(value), value]))
    if isinstance(value, float):
        return blob(b"f" + struct.pack(">d", value))
    if isinstance(value, bytes):
        return blob(b"b" + value)
    if isinstance(value, (np.generic, np.ndarray)):
        return array_digest(value)
    typename = type_name(value)
    if typename.startswith("shapely.") and hasattr(value, "wkb"):
        return blob(b"shapely" + value.wkb)
    if typename.startswith("torch.") and str(getattr(value, "dtype", "")) == "torch.bfloat16":
        torch = sys.modules["torch"]
        raw = value.detach().reshape(-1).view(torch.uint8).cpu().numpy()
        return blob(_json(["torch.bfloat16", list(value.shape), array_digest(raw)]))
    if typename in ("torch.device", "open3d.cpu.pybind.core.Device", "open3d.cuda.pybind.core.Device") or isinstance(value, np.dtype):
        return blob(_json([typename, str(value)]))
    if ((typename.startswith("torch.") and hasattr(value, "detach"))
            or (typename.startswith("cupy.") and hasattr(value, "get"))
            or (typename.startswith("open3d.") and hasattr(value, "numpy"))):
        return array_digest(as_numpy(value))
    if isinstance(value, Mapping):
        pairs = sorted((value_digest(k), value_digest(v)) for k, v in value.items())
        return blob(_json(["mapping", pairs]))
    if isinstance(value, (list, tuple, deque, set, frozenset)):
        items = [value_digest(v) for v in value]
        if isinstance(value, (set, frozenset)):
            items.sort()
        return blob(_json([typename, items]))
    if typename.startswith("vlfm.") or typename == "types.SimpleNamespace":
        return blob(_json([typename, value_digest(_public_fields(value))]))
    raise TypeError(typename)


def _tensor_rows(tensor, rows):
    if not len(rows):
        return np.empty((0,) + tuple(tensor.shape[1:]), dtype=np.float32)
    if isinstance(tensor, np.ndarray):
        return tensor[rows]
    if type_name(tensor).startswith("open3d."):
        import open3d.core as o3c
        indices = o3c.Tensor(np.asarray(rows, dtype=np.int64), device=tensor.device)
        return as_numpy(tensor[indices])
    return as_numpy(tensor[rows.tolist()])


def _active(mapping):
    indices = as_numpy(mapping.active_buf_indices()).reshape(-1)
    keys = _tensor_rows(mapping.key_tensor(), indices)
    if len(keys):
        order = np.lexsort(keys.T[::-1])
        return indices[order], keys[order]
    return indices, keys


def _logical_table(mapping):
    rows, keys = _active(mapping)
    return [array_digest(keys)] + [array_digest(_tensor_rows(v, rows)) for v in mapping.value_tensors()]


def _semantic_state(point_state, branch):
    """Logical voxel keys are ordered by coordinates, never by allocation addresses."""
    s = point_state
    rows, keys = _active(s.world.hashmap())
    data = {"block_keys": array_digest(keys), "embedding_indices": array_digest(_tensor_rows(s.emb_keys, rows)),
            "confidence": _logical_table(s.conf_hash_map), "scale_scores": _logical_table(s.hash_scale_score)}
    if branch:
        # Restrict TSDF/color to observed voxels within active blocks. Unallocated
        # buffer slots and unobserved storage can have irrelevant byte contents.
        chunks = []
        for first in range(0, len(rows), 128):
            block = rows[first:first+128]
            w = _tensor_rows(s.world.attribute("weight"), block)
            mask = w.reshape(-1) > 0
            tsdf = _tensor_rows(s.world.attribute("tsdf"), block).reshape(-1)[mask]
            color = _tensor_rows(s.world.attribute("color"), block).reshape(-1, 3)[mask]
            chunks.append([array_digest(w), array_digest(tsdf), array_digest(color)])
        data["world_attributes"] = chunks
        data["embedding_bank"] = value_digest(s.embedding_book)
        data["embedding_count"] = value_digest(s.count)
    return data


class PrefixRecorder:
    def __init__(self, path, uid):
        self.stream = Path(path).open("x", encoding="utf-8", buffering=1)
        self._write(dict(phase="header", uid=uid, schema=SCHEMA, limits=LIMITATIONS,
                         python_hash_seed=os.environ.get("PYTHONHASHSEED"), skipped=sorted(SKIP)))
        self.count = 0
        self.step = None
        self.branch_t = None
        self.gaps = set()
        self.cp_random = None
        self.planner_hook = None

    def _write(self, record):
        self.stream.write(_json(record).decode() + "\n")

    def _capture(self, groups, name, fn):
        try:
            groups[name] = value_digest(fn())
        except (TypeError, AttributeError, ValueError, RuntimeError, IndexError, KeyError) as exc:
            # Unknown native types fail the certificate without aborting navigation.
            # Only record exception class, since exception text may include addresses.
            self.gaps.add(name + "/" + type(exc).__name__)
            groups[name] = "unavailable"

    def _hook_random(self):
        cp = sys.modules.get("cupy")
        if cp is None or self.cp_random is not None:
            return
        orig = cp.random.random

        def observed(*args, **kwargs):
            output = orig(*args, **kwargs)
            if self.step is not None and self.branch_t is None:
                record = {}
                self._capture(record, "draw", lambda: output)
                self.events.setdefault("cupy_draws", []).append(record["draw"])
            return output

        self.cp_random = (cp.random, orig, observed)
        cp.random.random = observed

    def _hook_planner(self, planner):
        if self.planner_hook is not None:
            return
        original = planner.infer
        prior = vars(planner).get("infer")

        def infer(*args, **kwargs):
            active = self.step is not None and self.branch_t is None
            fields = {}
            if active:
                self._capture(fields, "ordered_input", lambda: [args, kwargs])
            result = original(*args, **kwargs)
            if active:
                self._capture(fields, "ordered_output", lambda: result)
                self.events.setdefault("route_solver_calls", []).append(fields)
            return result

        planner.infer = infer
        self.planner_hook = (planner, prior, infer)

    def _rng(self, groups):
        self._capture(groups, "rng/python", random.getstate)
        self._capture(groups, "rng/numpy", np.random.get_state)
        torch = sys.modules.get("torch")
        if torch is not None:
            self._capture(groups, "rng/torch_cpu", torch.get_rng_state)
            if torch.cuda.is_initialized():
                self._capture(groups, "rng/torch_active_cuda", torch.cuda.get_rng_state)
        if sys.modules.get("cupy") is None:
            self.gaps.add("rng/cupy_module_absent")

    def _state(self, p, branch):
        result = {}
        for k,v in _public_fields(p, SPECIAL).items():
            self._capture(result, "policy/" + k, lambda: v)
        self._capture(result, "cache", lambda: p._observations_cache)
        self._capture(result, "objects", lambda: [p._object_map.clouds, p._object_map.last_target_coord])
        self._capture(result, "floors/current", lambda: [i for i, f in enumerate(p._obstacle_map_list)
                                                           if f is p._obstacle_map])
        for i, floor in enumerate(p._obstacle_map_list):
            for k,v in _public_fields(floor).items():
                self._capture(result, "floor/%d/%s" % (i,k), lambda: v)
        self._capture(result, "value_map", lambda: _public_fields(p._value_map, {"_obstacle_map"}))
        self._capture(result, "acyclic/history", lambda: p._acyclic_enforcer.history)
        self._capture(result, "planner", lambda: p.path_planner)
        self._capture(result, "pointnav/hidden", lambda: p._pointnav_policy.pointnav_test_recurrent_hidden_states)
        self._capture(result, "pointnav/previous_action", lambda: p._pointnav_policy.pointnav_prev_actions)
        self._capture(result, "slam/history", lambda: _public_fields(p.slam, {"point_state"}))
        self._capture(result, "voxels/history", lambda: _public_fields(p.slam.point_state, LARGE))
        self._capture(result, "voxels/active", lambda: _semantic_state(p.slam.point_state, branch))
        self._rng(result)
        return result

    def begin(self, policy, values):
        if self.branch_t is not None:
            return
        t = int(policy._num_steps)
        if self.step is not None or t != self.count:
            raise ValueError("Prefix observer decision clock is discontinuous")
        self.step = t
        self.events = {}
        self._hook_random()
        self._hook_planner(policy.path_planner)
        groups = self._state(policy, False)
        for name in ("observations", "masks", "prev_actions", "rnn_hidden_states"):
            self._capture(groups, "input/" + name, lambda: values[name])
        self._write(dict(phase="begin", t=t, groups=groups))

    def event(self, marker, state, values):
        if self.branch_t is not None or self.step is None:
            return
        fields = {}
        names = {
            "primary_raw": ["detections"], "fallback_raw": ["detections"], "filtered": ["detections","stair_detections"],
            "mask": ["idx","object_mask","bbox_denorm"], "vqa": ["answer","determine"],
            "comparison_reset": ["answer_color","object_idx"], "append": ["global_cloud","object_name"],
            "prune": ["range_id"], "lookup": ["goal"], "pointnav": ["goal","stop"],
            "new_best": ["closest_point_2d"], "reuse_near": ["closest_point_2d"], "reuse_far": ["closest_point_2d"],
            "pointnav_network": ["action"], "navigation": ["goal","cur_dis_to_goal","theta"],
        }.get(marker, [])
        for name in names:
            def observed_field():
                v = values[name]
                if name in ("detections", "stair_detections"):
                    return [v.boxes, v.logits, v.phrases]
                return v
            self._capture(fields, name, observed_field)
        self.events.setdefault("policy_events", []).append([marker, fields])

    def _event_groups(self):
        return {k: value_digest(v) for k,v in self.events.items()}

    def before_gate(self, policy, values, witness):
        if self.step is None or self.branch_t is not None or policy._num_steps != self.step:
            raise ValueError("Unexpected or repeated branch checkpoint")
        groups = self._state(policy, True)
        groups.update(self._event_groups())
        for name in ("goal", "g", "r", "invalid_xy"):
            self._capture(groups, "gate/" + name, lambda: values[name])
        self._capture(groups, "gate/witness", lambda: witness)
        self.branch_t = self.step
        self._write(dict(phase="branch", t=self.step, groups=groups))
        self.step = None

    def finish(self, policy, values):
        if self.branch_t is not None:
            return
        if self.step is None or self.step != policy._num_steps:
            raise ValueError("Unexpected action in prefix capture")
        groups = self._event_groups()
        self._capture(groups, "action", lambda: [policy.mode,int(values["action_numpy"]),values["goal"]])
        self._write(dict(phase="finish", t=self.step, groups=groups))
        self.step = None
        self.count += 1

    def close(self):
        if self.stream.closed:
            return
        if self.cp_random is not None:
            mod, orig, wrapper = self.cp_random
            if mod.random is wrapper:
                mod.random = orig
        if self.planner_hook is not None:
            planner, prior, wrapper = self.planner_hook
            if planner.infer is wrapper:
                if prior is None:
                    del planner.infer
                else:
                    planner.infer = prior
        self._write(dict(phase="footer", completed=self.count, branch_t=self.branch_t, open_step=self.step,
                         gaps=sorted(self.gaps)))
        self.stream.close()


def _read(path):
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if len(rows) < 2 or rows[0].get("phase") != "header" or rows[-1].get("phase") != "footer":
        return None
    clock = 0
    expected = "begin"
    branch = None
    for row in rows[1:-1]:
        phase = row["phase"]
        if branch is not None or row["t"] != clock or not isinstance(row["groups"], dict):
            return None
        if phase == expected == "begin":
            expected = "finish"
        elif phase == expected == "finish":
            expected = "begin"
            clock += 1
        elif phase == "branch" and expected == "finish":
            branch = clock
        else:
            return None
    foot = rows[-1]
    if (foot["completed"] != clock or foot["branch_t"] != branch or foot["open_step"] is not None
            or (branch is None and (expected != "begin" or clock == 0))):
        return None
    return rows


def compare_files(control_path, treatment_path):
    out = dict(status="partial_or_missing_footer", matched_decisions=0, branch_t=None, first_difference=None,
               scope="observed policy state and executed prefix", limitations=LIMITATIONS)
    try:
        a,b = (_read(path) for path in (control_path,treatment_path))
    except (OSError, KeyError, TypeError, ValueError):
        return out
    if a is None or b is None:
        return out
    if a[0] != b[0] or a[0].get("schema") != SCHEMA:
        keys = sorted(k for k in set(a[0]) | set(b[0]) if a[0].get(k) != b[0].get(k))
        return dict(out,status="identity_or_schema_mismatch",first_difference=dict(phase="header",t=None,groups=keys))
    for x,y in zip(a[1:], b[1:]):
        if x["phase"] != y["phase"] or x.get("t") != y.get("t"):
            return dict(out,status="prefix_diverged",
                        first_difference=dict(phase="structure",t=out["matched_decisions"],groups=[x["phase"],y["phase"]]))
        if x["phase"] == "footer":
            break
        gx,gy = x["groups"],y["groups"]
        diffs = sorted(k for k in set(gx)|set(gy) if gx.get(k) != gy.get(k))
        if diffs:
            return dict(out,status="prefix_diverged",first_difference=dict(phase=x["phase"],t=x["t"],groups=diffs))
        if x["phase"] == "finish":
            out["matched_decisions"] += 1
    gaps = sorted(set(a[-1]["gaps"])|set(b[-1]["gaps"]))
    if gaps:
        return dict(out,status="incomplete_capture",capture_gaps=gaps)
    t = a[-1]["branch_t"]
    return dict(out,status="matched_no_trigger" if t is None else "matched_branch_prefix",branch_t=t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control",type=Path)
    p.add_argument("treatment",type=Path)
    args = p.parse_args()
    print(json.dumps(compare_files(args.control,args.treatment),indent=2))
