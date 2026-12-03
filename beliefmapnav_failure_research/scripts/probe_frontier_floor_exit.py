"""Run two synthetic floor states through the pinned BaseITMPolicy._explore."""

import __future__
import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


METHOD_SHA256 = "86d205ed9f215eaa44b16b7755aee1b6905fcf74c7b6e75f36d5a4f9df25cdb1"


def load_explore(path):
    source = path.read_text(encoding="utf-8")
    cls = next(node for node in ast.parse(source).body
               if isinstance(node, ast.ClassDef) and node.name == "BaseITMPolicy")
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_explore")
    method_source = ast.get_source_segment(source, method)
    if hashlib.sha256(method_source.encode()).hexdigest() != METHOD_SHA256:
        raise ValueError("The _explore source differs from the audited release.")
    namespace = {"np": np}
    # Delay Habitat type annotations. The two paths exercised here use NumPy only.
    module = ast.Module(body=[method], type_ignores=[])
    code = compile(module, str(path), "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)
    return namespace["_explore"]


def exercise(explore, has_up):
    lower = SimpleNamespace(_this_floor_explored=False)
    upper = SimpleNamespace(_this_floor_explored=True)
    current = SimpleNamespace(
        _disabled_frontiers=set(), _reinitialize_flag=True,
        _this_floor_explored=False, _has_up_stair=has_up, _has_down_stair=True,
        _explored_up_stair=False, _explored_down_stair=False,
        _up_stair_frontiers=np.array([[1.0, 1.0]]),
        _down_stair_frontiers=np.array([[2.0, 2.0]]),
    )
    calls = []

    def pointnav(xy):
        calls.append(xy.tolist())
        return "POINTNAV_REQUEST"

    # Do not provide a ranker; invoking it unexpectedly makes the probe fail.
    policy = SimpleNamespace(
        _observations_cache={"frontier_sensor": np.empty((0, 2))},
        _obstacle_map=current, _obstacle_map_list=[lower, current, upper],
        _cur_floor_index=1, infeasible_frontiers=[],
        _stop_action="STOP", _pointnav=pointnav,
    )
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        result = explore(policy, {})
    return {"current_has_up_stair": has_up, "returned": result,
            "pointnav_goals": calls, "stdout": stdout.getvalue().splitlines()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("itm_policy", type=Path, help="Path to the audited itm_policy.py")
    explore = load_explore(parser.parse_args().itm_policy)
    both, down = [exercise(explore, has_up) for has_up in (True, False)]
    if not (both["returned"] == "STOP" and not both["pointnav_goals"]
            and both["stdout"] == ["In all floors, no frontiers found during exploration, stopping."]
            and down["returned"] == "POINTNAV_REQUEST" and down["pointnav_goals"] == [[2.0, 2.0]]
            and not down["stdout"]):
        raise RuntimeError(f"Unexpected branch results: {both!r}, {down!r}")
    print(json.dumps({"method_sha256": METHOD_SHA256, "synthetic_cases": [both, down]}, indent=2))


if __name__ == "__main__":
    main()
