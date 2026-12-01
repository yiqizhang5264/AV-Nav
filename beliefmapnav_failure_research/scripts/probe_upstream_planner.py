"""Exercise the pinned published planning arithmetic on CPU with synthetic inputs."""

import argparse
import ast
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Set

import numpy as np


COMMIT = "c9800d09c2e0f0203a0efbee976d421afade7456"
PLANNER = "vlfm/planner/SA_inte.py"
CYCLES = "vlfm/policy/utils/acyclic_enforcer.py"
EXPECTED = {
    PLANNER: "f9a331654615faa0157d808aae00b3b9b647f810db3f9a52a8f20127b7ec034f",
    CYCLES: "f6f182c409885200c640f7e27b0de4a0349e87e43de116b51d60fd4f372c072d",
}


def load_definitions(checkout, filename, names):
    blob = subprocess.check_output(["git", "-C", str(checkout), "show", f"{COMMIT}:{filename}"])
    if hashlib.sha256(blob).hexdigest() != EXPECTED[filename]:
        raise ValueError(f"Unexpected source digest for {filename}")
    nodes = [node for node in ast.parse(blob).body if getattr(node, "name", None) in names]
    module = ast.Module(body=nodes, type_ignores=[])
    # Only the reviewed definitions are run. NumPy supplies cp.zeros in the distance matrix.
    namespace = {"np": np, "cp": np, "time": time, "Set": Set, "Any": Any}
    exec(compile(module, filename, "exec"), namespace)
    return namespace


def probe(checkout):
    funcs = load_definitions(checkout, PLANNER, {"abs_angle", "build_distance_matrix", "build_index_matrix_paths"})
    cycle = load_definitions(checkout, CYCLES, {"AcyclicEnforcer", "StateAction"})
    points = np.array([[0., 0.], [1., 0.], [3., 0.]])
    gains = np.array([0., 1., 2.])
    paths = [[0, 1, 2], [0, 2, 1]]
    indices = funcs["build_index_matrix_paths"](paths)
    actual = funcs["build_distance_matrix"](points, gains, ignore_rot=True)
    distance = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    zero_rotation = distance * (1 - gains / gains.max() / 2)
    enforcer = cycle["AcyclicEnforcer"]()
    enforcer.add_state_action(points[0], points[1], (1., 2.))
    with np.errstate(invalid="ignore", divide="ignore"):
        no_gain = funcs["build_distance_matrix"](points, np.zeros(len(points)), ignore_rot=True)
    return {
        "scope": "synthetic CPU arithmetic, no Habitat episode or GPU inference",
        "commit": COMMIT,
        "source_sha256": EXPECTED,
        "numpy_version": np.__version__,
        "points": points.tolist(),
        "gains": gains.tolist(),
        "permutations": paths,
        "same_heading_angle_rad": float(funcs["abs_angle"](0., 0., "rad")),
        "upstream_cost": np.tensordot(indices, actual, axes=([1, 2], [0, 1])).tolist(),
        "zero_rotation_control_cost": np.tensordot(indices, zero_rotation, axes=([1, 2], [0, 1])).tolist(),
        "all_zero_gains_finite_entries": int(np.isfinite(no_gain).sum()),
        "all_zero_gains_matrix_size": int(no_gain.size),
        "identical_state_action_recognized": enforcer.check_cyclic(points[0], points[1], (1., 2.)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Local Git repository containing the upstream commit")
    print(json.dumps(probe(parser.parse_args().checkout), indent=2, allow_nan=False))
