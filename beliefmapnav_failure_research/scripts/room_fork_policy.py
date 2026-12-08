"""Commit a normal exploration decision to one of two historical frontier points."""
import argparse
import ast
import gzip
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np

import run_aa_sentinel as sentinel


CASES = {
    "p53SfW6mjZe:91": (317, (7.3177, -3.8177), (-6.625, 4.225)),
    "p53SfW6mjZe:50": (386, (7.05, -1.1), (-5.775, 7.725)),
}
BASE = "vlfm.policy.base_objectnav_policy"
ITM = "vlfm.policy.itm_policy"
HASHES = {
    BASE: "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d",
    ITM: "4f12ea61bd85ddc61bbf083a7a930c7d3f911f6177667a2074e1489cc52ac605",
}
EPISODE_BUDGET = 500


def encode_array(a):
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class Unaligned(Exception):
    pass


class Recorder:
    def __init__(self, out, row, tape, arm):
        self.out = out
        self.step, factual, alternative = CASES[row["episode_uid"]]
        self.expected = np.array([factual, alternative], dtype=np.float64)
        self.arm = arm
        self.history = tape
        self.images = Path(row["image_dir"])
        self.events = (out / "fork.jsonl").open("x", encoding="utf-8", buffering=1)
        self.aim = None
        self.chosen = False
        self.released = False
        self.coordinates_on_missing = os.environ.get("BMN_ROOM_FORK_CONDITION") == "historical_xy_when_missing"
        self.override_gate_goal = False
        self.committed = []
        self.calls = 0

    def log(self, event, **values):
        self.events.write(json.dumps(dict(event=event, **values), allow_nan=False) + "\n")

    def aligned_camera(self, policy):
        import cv2
        rgb = policy._observations_cache["object_map_rgbd"][0][0]
        path = self.images / f"{self.step}.jpg"
        stored = cv2.imread(str(path))
        if stored is None or stored.shape[:2] != (1000, 7733):
            raise Unaligned("unexpected original image dimensions")
        # The historical RGB panel was linearly resized; the interior excludes borders.
        height, width = rgb.shape[:2]
        panel_width = int(width * stored.shape[0] / height)
        hist = cv2.cvtColor(stored[:, :panel_width], cv2.COLOR_BGR2RGB)
        live = cv2.resize(rgb, (panel_width, stored.shape[0]))
        a = cv2.resize(hist[32:-32, 32:-32], (80, 60), interpolation=cv2.INTER_AREA)
        b = cv2.resize(live[32:-32, 32:-32], (80, 60), interpolation=cv2.INTER_AREA)
        mae = float(np.abs(a.astype(float)-b.astype(float)).mean())
        self.log("camera_gate", t=self.step, mean_absolute_error_0_255=mae,
                 original_jpg=str(path), original_jpg_sha256=sentinel.checksum(path),
                 rgb_sha256=encode_array(rgb), depth_sha256=encode_array(policy._observations_cache["nav_depth"]))
        if mae > 4:
            raise Unaligned(f"camera does not match the historical RGB panel: {mae:.3f}")

    def select(self, policy, idx, points, scores, previous_values):
        if policy._num_steps != self.step:
            return idx
        if self.chosen:
            raise RuntimeError("two selections at the target step")
        points = np.asarray(points, dtype=float)
        distances = np.linalg.norm(points[None, :, :2] - self.expected[:, None, :], axis=-1)
        nearest = distances.argmin(axis=1)
        errors = distances[np.arange(2), nearest]
        self.aligned_camera(policy)
        self.log("candidates", t=self.step, robot_xy=policy._observations_cache["robot_xy"].tolist(),
                 heading=float(policy._observations_cache["robot_heading"]), previous_goal=policy._last_goal.tolist(),
                 route_xy=points.tolist(), route_scores=np.asarray(scores).tolist(),
                 pre_solver_top2=np.asarray(previous_values).tolist(), native_idx=int(idx),
                 historical_xy=self.expected.tolist(), nearest_idx=nearest.tolist(), errors_m=errors.tolist(),
                 previous_frontier=policy._last_frontier.tolist(), native_matches_historical=(idx==nearest[0]).item())
        if nearest[0] == nearest[1] or np.any(errors > .10):
            if not self.coordinates_on_missing:
                raise Unaligned("historical frontier pair is missing from the live route")
            self.choose_fixed(t=self.step, reason="one_or_both_missing_in_recomputed_route")
            return idx
        k = nearest[0 if self.arm == "original" else 1]
        self.aim = points[k, :2].copy()
        self.chosen = True
        return int(k)

    def choose_fixed(self, t, reason):
        self.aim = self.expected[0 if self.arm == "original" else 1].copy()
        self.chosen = True
        self.override_gate_goal = True
        self.log("historical_coordinate_intervention",t=t,reason=reason,aim=self.aim.tolist())

    def offered(self, policy, point):
        if policy._num_steps==self.step and self.override_gate_goal:
            return self.aim
        return point

    def release(self, t, reason):
        self.log("release", t=t, reason=reason, policy_calls=len(self.committed))
        self.released = True

    def follow(self, policy):
        # _explore is called after normal target navigation and stair-mode arbitration.
        t = int(policy._num_steps)
        if not self.chosen or self.released or t <= self.step:
            return None
        pos = np.asarray(policy._observations_cache["robot_xy"], dtype=float)
        distance = float(np.linalg.norm(pos - self.aim))
        if distance <= .50:
            self.release(t, "arrival_within_0.50m")
            return None
        # A retired frontier is still a valid spatial destination. Persist using the
        # original PointNav, while normal target detections can supersede it every step.
        action = policy._pointnav(self.aim, stop=False)
        native = int(action.item())
        if native == 0:
            # Match the source's conversion for exploration goals, then release to
            # avoid forcing repeated forward commands against a failed destination.
            action = action.clone()
            action[0] = 1
            policy.infeasible_frontiers.append(self.aim.copy())
            self.release(t, "native_pointnav_stop")
        self.log("follow", t=t, rho_m=distance, native_pointnav_action=native)
        return action

    def retarget_empty(self, policy):
        if policy._num_steps!=self.step or not self.coordinates_on_missing or self.chosen:
            return None
        self.aligned_camera(policy)
        self.choose_fixed(self.step, "empty_after_original_frontier_filters")
        policy._last_frontier=self.aim.copy()
        action=policy._pointnav(self.aim, stop=False)
        if int(action.item())==0:
            self.release(self.step,"native_pointnav_stop")
            action=action.clone()
            action[0]=1
        return action

    def action(self, policy, action, v):
        t = int(policy._num_steps)
        if t != self.calls or t >= len(self.history):
            raise RuntimeError(f"unexpected policy step {t}, expected {self.calls}")
        self.calls += 1
        mode, orig_action = self.history[t]
        native = int(action.item())
        applied = orig_action if t < self.step else native
        forced = t < self.step and native != applied
        if t == self.step and not self.chosen:
            raise Unaligned(f"no normal exploration selection at t{t}, mode {policy.mode}")
        if self.chosen and not self.released:
            if policy.mode == "explore":
                self.committed.append(t)
            else:
                self.release(t, f"superseded_by_{policy.mode}")
        # Return a new action tensor rather than updating a shared action constant.
        self.log("action", t=t, native=native, applied=applied, forced=forced, mode=policy.mode,
                 historic_mode=mode, historical_action=orig_action, aim=policy._last_goal.tolist(),
                 robot_xy=policy._observations_cache["robot_xy"].tolist(),
                 rgb_sha256=encode_array(policy._observations_cache["object_map_rgbd"][0][0]),
                 depth_sha256=encode_array(policy._observations_cache["nav_depth"]))
        if forced:
            return action.new_full(action.shape, applied)
        return action


class Instrument(ast.NodeTransformer):
    def __init__(self, module):
        self.module = module
        self.found = set()

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        if self.module == ITM and node.name == "_explore":
            self.found.add("follow")
            node.body[:0] = ast.parse(
                "_committed_action = _room_fork.follow(self)\n"
                "if _committed_action is not None:\n    return _committed_action"
            ).body
        return node

    def visit_If(self,node):
        node=self.generic_visit(node)
        if self.module==ITM and node.lineno==206:
            self.found.add("empty")
            node.body[:0]=ast.parse(
                "_specified_action = _room_fork.retarget_empty(self)\n"
                "if _specified_action is not None:\n    return _specified_action"
            ).body
        return node

    def visit_Assign(self, node):
        if self.module == ITM and node.lineno == 514:
            if ast.unparse(node) != "best_frontier = sorted_pts[best_frontier_idx]":
                raise RuntimeError("unrecognized frontier selection site")
            self.found.add("select")
            assign = ast.parse("best_frontier_idx = _room_fork.select(self, best_frontier_idx, sorted_pts, sorted_values, top_two_values)").body[0]
            return [assign, node]
        if self.module == ITM and node.lineno==515:
            update=ast.parse("best_frontier = _room_fork.offered(self, best_frontier)").body[0]
            self.found.add("retarget")
            return [node, update]
        if self.module == BASE and node.lineno == 507:
            if not ast.unparse(node).startswith("action_numpy = pointnav_action.detach()"):
                raise RuntimeError("unrecognized action site")
            self.found.add("action")
            return [ast.parse("pointnav_action = _room_fork.action(self, pointnav_action, locals())").body[0], node]
        return node


def instrument(path, module):
    if sentinel.checksum(path) != HASHES[module]:
        raise ValueError("deployed policy digest differs: " + module)
    # Use ast.dump to validate anchors on both Python 3.8+ and newer interpreters.
    if not hasattr(ast, "unparse"):
        raise RuntimeError("instrumentation requires a Python interpreter with ast.unparse")
    visitor = Instrument(module)
    tree = visitor.visit(ast.parse(path.read_bytes(), filename=str(path)))
    if visitor.found != ({"follow", "select", "retarget", "empty"} if module == ITM else {"action"}):
        raise ValueError("missing deployment instrumentation sites")
    return compile(ast.fix_missing_locations(tree), str(path), "exec", dont_inherit=True)


class Loader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, rec):
        self.rec = rec

    def find_spec(self, fullname, path, target=None):
        if fullname not in HASHES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        spec.loader = self
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, mod):
        mod._room_fork = self.rec
        exec(instrument(Path(mod.__spec__.origin), mod.__name__), mod.__dict__)


def read_tape(root, uid):
    with gzip.open(root / "diagnostics/module_events_02/timeline.jsonl.gz", "rt") as f:
        for line in f:
            entry = json.loads(line)
            if entry["episode_uid"] != uid:
                continue
            rows = entry["rows"]
            if [r["policy_step"] for r in rows] != list(range(500)):
                raise ValueError("required historical 500-step contiguous tape")
            return [(r["mode"], int(r["action"])) for r in rows]
    raise KeyError(uid)


def run(args):
    root, dest = args.root.resolve(), args.dest.resolve()
    row = sentinel.indexed(root, args.uid, "room_forks")
    rec = Recorder(dest, row, read_tape(root, args.uid), args.arm)
    if set(HASHES).intersection(sys.modules):
        raise RuntimeError("research hook must precede policy imports")
    sys.meta_path.insert(0, Loader(rec))
    # Preserve drawing and computation. Persist only the gate and suffix samples.
    import cv2
    write = cv2.imwrite
    def selected_write(path, raster, *options):
        name = Path(path)
        if "merge_images" in name.parts and name.suffix == ".jpg" and name.stem.isdigit():
            t = int(name.stem)
            if abs(t-rec.step)>1 and not (t >= rec.step and (t-rec.step)%24==0):
                return True
        return write(path, raster, *options)
    cv2.imwrite = selected_write
    rec.log("header", uid=args.uid, arm=args.arm, gate=rec.step, horizon=EPISODE_BUDGET-rec.step,
            condition=os.environ.get("BMN_ROOM_FORK_CONDITION","strict_historical_candidates"),
            source_sha256=HASHES, tape_sha256=hashlib.sha256(bytes(a for _,a in rec.history)).hexdigest())
    sys.argv = ["vlfm.run", *args.overrides]
    try:
        runpy.run_module("vlfm.run", run_name="__main__", alter_sys=True)
    except Unaligned as exc:
        rec.log("end", status="gate_unaligned", reason=str(exc), steps=rec.calls)
        return
    except BaseException as exc:
        rec.log("end", status="error", reason=repr(exc), steps=rec.calls)
        raise
    else:
        rec.log("end", status="natural_terminal", steps=rec.calls, activated=rec.chosen,
                committed_actions=rec.committed)
    finally:
        rec.events.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("uid", choices=CASES)
    p.add_argument("arm", choices=["original", "bedroom"])
    p.add_argument("overrides", nargs=argparse.REMAINDER)
    run(p.parse_args())
