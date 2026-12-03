"""Compare historical distance updates and earlier offline approximations on one native action sequence."""
import argparse
import ast
import collections.abc
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np

import probe_action_geometry as geometry
import probe_habitat_motion as motion
from validate_tail_geometry import distance_query_indices


def source_method(path, class_name, method_name, scope):
    # Execute the installed historical method against a minimal native-simulator adapter.
    # The remaining Habitat training/evaluation stack has no role in this kinematic test.
    code = path.read_text(encoding="utf-8")
    cls, = [node for node in ast.parse(code).body if isinstance(node, ast.ClassDef) and node.name == class_name]
    method, = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name]
    exec("from __future__ import annotations\n" + ast.get_source_segment(code, method), scope)
    return scope[method_name]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("lab", type=Path, help="Historical installed habitat-lab directory containing habitat/")
    p.add_argument("uid")
    p.add_argument("step", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    import habitat_sim as hs
    row, = [r for r in geometry.read_csv(a.index) if r["episode_uid"] == a.uid]
    stderr = Path(row["provenance_path"]).with_name("stderr.log")
    run = geometry.settings(stderr)
    flat, _ = geometry.extract_config(stderr)
    episode, mesh, _, groups, _ = geometry.episode_geometry(row, run)
    actions = geometry.read_actions(row)
    cfg, _ = motion.create_config(hs, row, episode, mesh, run, flat)
    engine = hs.Simulator(cfg)
    nav = a.lab / "habitat/tasks/nav/nav.py"
    sim = a.lab / "habitat/sims/habitat_simulator/habitat_simulator.py"
    scope = dict(np=np, habitat_sim=hs, Sequence=collections.abc.Sequence)
    update = source_method(nav, "DistanceToGoal", "update_metric", scope)
    geodesic = source_method(sim, "HabitatSim", "geodesic_distance", scope)
    ends = np.concatenate([v for _, _, v in groups])
    try:
        agent = engine.get_agent(0)
        adapter = SimpleNamespace(pathfinder=engine.pathfinder, get_agent_state=agent.get_state)
        adapter.geodesic_distance = MethodType(geodesic, adapter)
        measure = SimpleNamespace(_sim=adapter, _previous_position=None, _distance_to="VIEW_POINTS",
                                  _episode_view_points=ends)
        ep = SimpleNamespace(_shortest_path_cache=None)
        state = agent.get_state()
        state.position, state.rotation, state.sensor_states = episode["start_position"], episode["start_rotation"], {}
        agent.set_state(state, True)
        truth, poses = [], []
        for action in [None] + actions:
            if action in (1, 2, 3):
                agent.act(action)
            update(measure, ep)
            truth.append(float(measure._metric))
            poses.append(agent.get_state().position.copy())
        idx = distance_query_indices(poses)
        old_query = geometry.distance_query(hs, engine.pathfinder, ends)
        raw_memo = [old_query(pos) for pos in poses]
        chronological = geometry.distance_query(hs, engine.pathfinder, ends)
        cached_memo = [chronological(poses[i]) for i in idx]
        def fresh(pos):
            path = hs.MultiGoalShortestPath()
            path.requested_ends, path.requested_start = ends, pos
            engine.pathfinder.find_path(path)
            return float(path.geodesic_distance)
        raw_fresh = [fresh(pose) for pose in poses]
        t = a.step
        methods = {"historical_source": truth, "raw_positions_memo": raw_memo,
                   "historical_refresh_positions_memo": cached_memo, "fresh_request_at_raw_position": raw_fresh}
        result = dict(uid=a.uid, step=t, action=actions[t], state_count=len(poses), last_refresh=int(idx[t]),
                      measured_xyz=poses[t].tolist(), refresh_xyz=poses[idx[t]].tolist(),
                      step_minus_refresh_m=float(np.linalg.norm(poses[t]-poses[idx[t]])),
                      values={name:series[t] for name, series in methods.items()}, distance_traces_m=methods,
                      below_point_one_disagreements={name:sum((d < .1) != (ref < .1)
                          for d, ref in zip(series[:-1], truth[:-1])) for name, series in methods.items()},
                      source_sha256={str(f):geometry.checksum(f) for f in (nav, sim, Path(__file__))})
    finally:
        engine.close()
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k != "distance_traces_m"}))


if __name__ == "__main__":
    main()
