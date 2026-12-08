"""One paired rollout. Only a first near-count revocation may be postponed."""
import argparse
import ast
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np
import aa_observer as aa


def xy(value):
    if value is None:
        return None
    pair = np.asarray(value, dtype=np.float64)[:2]
    if pair.shape != (2,) or not np.isfinite(pair).all():
        raise ValueError("Expected a finite horizontal coordinate")
    return pair.tolist()


class NearGate:
    def __init__(self, arm):
        if arm not in ("control", "treatment"):
            raise ValueError(arm)
        self.arm = arm
        self.history = deque(maxlen=4)
        self.first_near = None
        self.first_qualifying = None
        self.reference = None
        self.release_steps = []

    def observe_lookup(self, t, goal, previous_mode):
        if self.reference is None:
            return
        if (t >= self.first_qualifying + 3 or previous_mode != "navigate" or
                goal is None or math.dist(goal, self.reference) > 0.20):
            self.reference = None

    def check(self, t, robot, goal, line, attempts):
        first = self.first_near is None
        if first:
            self.first_near = t
        hard = line == 300 and attempts > 80
        prefix = list(self.history)
        valid = (len(prefix) == 4 and [s["t"] for s in prefix] == list(range(t - 4, t)) and
                 all(s["mode"] == "navigate" and s["action"] in (1, 2, 3) and
                     s["goal_xy"] is not None for s in prefix))
        progress = drift = current_drift = None
        reference = None
        qualifies = False
        if valid:
            reference = prefix[-1]["goal_xy"]
            progress = math.dist(prefix[0]["robot_xy"], reference) - math.dist(robot, reference)
            drift = max(math.dist(row["goal_xy"], reference) for row in prefix)
            current_drift = math.dist(goal, reference)
            qualifies = progress > 0.10 and drift <= 0.20 and current_drift <= 0.20 and not hard
        if hard:
            self.reference = None
        elif first and qualifies:
            self.first_qualifying = t
            self.reference = reference.copy()
        active = self.reference is not None and t < self.first_qualifying + 3
        release = active and self.arm == "treatment"
        if release:
            self.release_steps.append(t)
        reason = ("attempt_limit" if hard else "would_defer" if active else
                  "ineligible_first" if first else "retain_original_revocation")
        return dict(line=line, original_near=True, hard_attempt=hard, first=first,
                    qualifies=qualifies, progress_m=progress, max_aim_drift_m=drift,
                    current_drift_m=current_drift, reference_xy=reference,
                    grace_start_t=self.first_qualifying, grace_reference_xy=self.reference,
                    release=release, reason=reason)

    def finish(self, row):
        self.history.append({key: row[key] for key in ("t", "mode", "action", "goal_xy", "robot_xy")})
        if row["mode"] != "navigate" or row["action"] == 0 or row["goal_xy"] is None:
            self.reference = None


def instrumented_policy(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != aa.DIGESTS[aa.POLICY]:
        raise RuntimeError("Deployment policy digest differs from the audited worker")
    return instrument_tree(ast.parse(raw, filename=str(path)))


def instrument_tree(tree):
    sites = {-259: "begin", -276: "lookup", 510: "action"}
    for line in (300, 319):
        branch, = (n for n in ast.walk(tree) if isinstance(n, ast.If) and n.lineno == line)
        test = branch.test if line == 319 else branch.test.values[0]
        if ast.dump(test) != ast.dump(ast.parse("self.navigation_steps > 20", mode="eval").body):
            raise ValueError(f"Unexpected original near-limit predicate at L{line}")
        hook = ast.parse(f"not _bmn_defer_near({line}, self, locals())", mode="eval").body
        altered = ast.copy_location(ast.BoolOp(op=ast.And(), values=[test, hook]), test)
        if line == 319:
            branch.test = altered
        else:
            branch.test.values[0] = altered
    transform = aa.AddObservations(sites)
    result = transform.visit(tree)
    if transform.found != sites.keys():
        raise RuntimeError("Not all original observation sites were located")
    return ast.fix_missing_locations(result)


class Loader(aa.ObserveImports):
    def find_spec(self, fullname, path, target=None):
        if fullname == aa.POLICY:
            return super().find_spec(fullname, path, target)
        return None

    def exec_module(self, mod):
        path = Path(mod.__spec__.origin)
        mod._bmn_aa_observe = self.recorder.observe
        mod._bmn_defer_near = self.recorder.check
        exec(compile(instrumented_policy(path), str(path), "exec", dont_inherit=True), mod.__dict__)


class PrefixComplete(Exception):
    pass


class Recorder:
    def __init__(self, out, arm, cap):
        if cap < 1:
            raise ValueError("CAP must be positive")
        out.mkdir(exist_ok=True, parents=True)
        self.end_path = out / "end.json"
        if self.end_path.exists():
            raise FileExistsError(self.end_path)
        self.events = (out / "events.jsonl").open("x", encoding="utf-8", buffering=1)
        self.gate = NearGate(arm)
        self.cap = cap
        self.steps = 0
        self.last_action = self.last_mode = self.row = None

    def observe(self, marker, policy, values):
        if marker == "begin":
            if policy._num_steps != self.steps or self.row is not None:
                raise ValueError("Expected a single contiguous episode")
            if self.steps >= self.cap:
                raise PrefixComplete()
            rgb = policy._observations_cache["object_map_rgbd"][0][0]
            self.row = dict(t=self.steps, mode_before=policy.mode,
                            rgb_sha256=hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
                            cap_check=None)
        elif marker == "lookup":
            goal = xy(values["goal"])
            self.row.update(lookup_goal_xy=goal, robot_xy=xy(values["robot_xy"]))
            self.gate.observe_lookup(self.steps, goal, policy.mode)
        elif marker == "action":
            row = self.row
            goal = xy(values["goal"]) if policy.mode == "navigate" else None
            row.update(mode=policy.mode, action=int(values["action_numpy"]), goal_xy=goal,
                       near_count=int(policy.navigation_steps), attempts=int(policy._try_to_navigate_step))
            self.events.write(json.dumps(row, allow_nan=False) + "\n")
            self.gate.finish(row)
            self.last_mode, self.last_action = row["mode"], row["action"]
            self.steps += 1
            self.row = None
        else:
            raise ValueError(marker)

    def check(self, line, policy, values):
        if self.row is None or self.row["cap_check"] is not None:
            raise ValueError("Duplicate or unaligned near-limit query")
        gate = self.gate.check(self.steps, xy(values["r"]), xy(values["g"]), line,
                               policy._try_to_navigate_step)
        gate.update(near_count_at_check=int(policy.navigation_steps),
                    attempts_at_check=int(policy._try_to_navigate_step))
        self.row["cap_check"] = gate
        return gate["release"]

    def finish(self, status, error=None):
        self.events.close()
        result = dict(status=status, steps=self.steps, last_action=self.last_action, last_mode=self.last_mode,
                      first_near_t=self.gate.first_near, first_qualifying_t=self.gate.first_qualifying,
                      release_steps=self.gate.release_steps, arm=self.gate.arm, cap=self.cap,
                      policy_sha256=aa.DIGESTS[aa.POLICY], error=error)
        with self.end_path.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("arm", choices=["control", "treatment"])
    parser.add_argument("cap", type=int)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if aa.POLICY in sys.modules:
        raise RuntimeError("Policy imported before research hook")
    rec = Recorder(args.outdir, args.arm, args.cap)
    sys.meta_path.insert(0, Loader(rec))
    sys.argv = ["vlfm.run", *args.overrides]
    try:
        runpy.run_module("vlfm.run", run_name="__main__", alter_sys=True)
    except PrefixComplete:
        rec.finish("prefix_cap")
    except BaseException as exc:
        try:
            rec.finish("error", f"{type(exc).__name__}: {exc}")
        except Exception as record_error:
            print(f"Diagnostic footer failed: {record_error}", file=sys.stderr)
        raise
    else:
        rec.finish("natural_terminal")


if __name__ == "__main__":
    main()
