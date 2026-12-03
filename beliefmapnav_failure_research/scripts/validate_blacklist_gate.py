"""Run CPU boundary checks on the exact deployed goal-gate statements."""
import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np


POLICY_SHA256 = "c2e2e89429adff7d9dff88646612b09a66606cde574fae798d9b31e24f3d7a0d"


def source_nodes(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != POLICY_SHA256:
        raise ValueError("Goal-gate source differs from the frozen v2 policy")
    return list(ast.walk(ast.parse(raw)))


def compile_gate(path, with_probe):
    nodes = source_nodes(path)
    gate, = (n for n in nodes if isinstance(n, ast.If) and n.lineno == 280 and n.end_lineno == 329)
    spatial, = (n for n in ast.walk(gate) if isinstance(n, ast.If) and n.lineno == 285)
    if with_probe:
        spatial.test = ast.BoolOp(op=ast.And(), values=[
            spatial.test, ast.UnaryOp(op=ast.Not(), operand=ast.Name(id="admit_once", ctx=ast.Load()))
        ])
    wrapper = ast.parse("def run(self, goal, robot_xy, admit_once):\n    return goal\n")
    wrapper.body[0].body.insert(0, gate)
    env = {"np": np, "print": lambda *args: None}
    exec(compile(ast.fix_missing_locations(wrapper), str(path), "exec"), env)
    return env["run"]


def navigate_dispatch(path):
    """Evaluate deployed near/far navigation guards, stopping at the original action call."""
    nodes = source_nodes(path)
    decision, = (n for n in nodes if isinstance(n, ast.If) and n.lineno == 489 and n.end_lineno == 498)
    # For a recorded explore decision to certify dispatch priorities, no gate
    # mutation may be read by an earlier stair, pitch or initialization test.
    mutated = {"goal", "navigation_steps", "_last_object_goal", "_try_to_navigate_step",
               "min_distance_xy", "_object_map", "invalied_navigation_goal"}
    for node in nodes:
        if isinstance(node, ast.If) and 333 <= node.lineno <= 478:
            read = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            read.update(n.attr for n in ast.walk(node.test) if isinstance(n, ast.Attribute))
            if read & mutated:
                raise ValueError("A higher-priority navigation guard reads a changed gate value")
    # Preserve each original condition and assignment up to the action call.
    # Never execute PointNav on a made-up recurrent state.
    leaf_labels = {492: "direct_stop", 495: "direct_move_forward", 498: "pointnav_allow_stop"}

    class LabelAction(ast.NodeTransformer):
        def visit_Assign(self, node):
            if node.lineno in leaf_labels:
                if (len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name)
                        or node.targets[0].id != "pointnav_action"):
                    raise ValueError("Action site no longer writes a navigation action")
                return ast.copy_location(ast.Return(ast.Constant(leaf_labels[node.lineno])), node)
            return node

    wrapper = ast.parse("def dispatch(self, cur_dis_to_goal):\n    pass")
    wrapper.body[0].body = [LabelAction().visit(decision)]
    env = {"np": np}
    exec(compile(ast.fix_missing_locations(wrapper), str(path), "exec"), env)
    return env["dispatch"]


def classify_dispatch(dispatch, record, released):
    base = dict(baseline_mode=record["baseline_mode"], baseline_action=record["baseline_action"],
                baseline_pointnav_calls=record.get("baseline_pointnav_calls"))
    if released["goal"] is None:
        return dict(base, status="not_retained_after_native_gate")
    if record["baseline_mode"] != "explore" or record["baseline_goal_after"] is not None:
        return dict(base, status="unverified_precedence_of_stair_pitch_and_initialization")
    rho = math.dist(record["xy"], released["goal"])
    prev_min = math.inf if released["min_distance"] is None else released["min_distance"]
    # Coordinates are rounded to 6 decimals. Avoid asserting a route when a
    # hidden fraction can change a strict comparison. The near-guard distances
    # are evaluated only while the far guard is false.
    margin = 0.000005
    near_bound = abs(rho - 0.6) <= margin or abs(abs(rho - prev_min) - 0.1) <= margin
    ambiguous = abs(rho - 1) <= margin or (rho < 1 and near_bound)
    if ambiguous:
        return dict(base, status="rounding_ambiguity_in_navigation_dispatch", estimated_rho_m=rho)
    leaf = dispatch(SimpleNamespace(min_distance_xy=prev_min), rho)
    return dict(base, status="source_dispatch_from_observed_explore_antecedent", released_mode="navigate",
                estimated_goal_xy=record["goal"], estimated_rho_m=rho, leaf=leaf,
                pointnav_allow_stop=True if leaf == "pointnav_allow_stop" else None,
                action_from_controller=None if leaf == "pointnav_allow_stop" else leaf)


def evaluate(kernel, inputs, admit_once):
    data = copy.deepcopy(inputs)
    state = SimpleNamespace(navigation_steps=data["counter"], _try_to_navigate_step=data["attempts"],
                            _last_object_goal=data["last"], min_distance_xy=data["min_distance"],
                            invalied_navigation_goal=data["entries"], mode=data["mode"])
    reset_calls = []
    state._object_map = SimpleNamespace(reset=lambda: reset_calls.append(True))
    goal = kernel(state, data["goal"], data["xy"], admit_once)
    return dict(goal=None if goal is None else goal.tolist(), reset_calls=len(reset_calls),
                entries=[list(map(float, entry)) for entry in state.invalied_navigation_goal],
                counter=state.navigation_steps, attempts=state._try_to_navigate_step,
                last=None if state._last_object_goal is None else state._last_object_goal.tolist(),
                min_distance=None if np.isinf(state.min_distance_xy) else state.min_distance_xy)


def boundary_checks(path):
    original = compile_gate(path, False)
    switched = compile_gate(path, True)
    goal = np.array([1.0, 0.0], dtype=np.float32)
    base = dict(xy=np.zeros(2, dtype=np.float32), goal=goal, entries=[[1.0, 0.0]],
                counter=3, attempts=4, last=goal.copy(), mode="navigate", min_distance=1.1)
    cases = [
        # Name, input overrides, admit-once flag, expected (goal retained, resets, entries, near count, attempts).
        ("spatial_hit", {}, False, (False, 1, 1, 0, 0)),
        ("admit_one_current_goal", {}, True, (True, 0, 1, 4, 4)),
        ("strict_radius_2m", {"entries": [[-1.0, 0.0]]}, False, (True, 0, 1, 4, 4)),
        ("nonempty_admit_counter_reaches_21", {"counter": 20}, True, (False, 1, 2, 0, 0)),
        ("nonempty_admit_attempts_80", {"attempts": 80}, True, (True, 0, 1, 4, 80)),
        ("nonempty_admit_attempts_81", {"attempts": 81}, True, (False, 1, 2, 0, 0)),
        ("deleted_last_entry_attempts_81", {"attempts": 81, "entries": []}, False, (True, 0, 0, 4, 81)),
        ("first_invalidation_at_21", {"entries": [], "counter": 20}, False, (False, 1, 1, 0, 0)),
        ("new_goal_restarts_count", {"last": None, "counter": 20}, True, (True, 0, 1, 1, 4)),
        ("no_current_goal", {"goal": None}, False, (False, 0, 1, 3, 0)),
        ("unrelated_region", {"entries": [[4.0, 4.0]]}, False, (True, 0, 1, 4, 4)),
    ]
    rows = []
    for name, override, admit, expected in cases:
        data = dict(base, **override)
        baseline = evaluate(original, data, False)
        if baseline != evaluate(switched, data, False):
            raise AssertionError(f"Disabled treatment changed a branch in {name}")
        result = evaluate(switched, data, admit)
        got = (result["goal"] is not None, result["reset_calls"], len(result["entries"]),
               result["counter"], result["attempts"])
        if got != expected:
            raise AssertionError(f"{name}: {got} differs from {expected}")
        rows.append(dict(case=name, once=admit, output=result))
    dispatch = navigate_dispatch(path)
    downstream = [
        (0.5, math.inf, "direct_stop"), (0.8, math.inf, "direct_move_forward"),
        (0.8, 0.81, "direct_stop"), (1.05, math.inf, "pointnav_allow_stop"),
    ]
    for rho, minimum, expected_leaf in downstream:
        leaf = dispatch(SimpleNamespace(min_distance_xy=minimum), rho)
        if leaf != expected_leaf:
            raise AssertionError(f"Navigation at {rho} m dispatched to {leaf} instead of {expected_leaf}")
    return dict(policy_sha256=POLICY_SHA256, source_lines=[280, 329], modified_predicate=285,
                inactive_hook_equal_to_original=len(rows), synthetic_cases=rows,
                navigation_dispatch_checks_passed=len(downstream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v2_policy", type=Path)
    args = parser.parse_args()
    print(json.dumps(boundary_checks(args.v2_policy), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
