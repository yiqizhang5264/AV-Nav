"""Replay historical actions on CPU and measure pre-decision ObjectNav STOP opportunities."""
import argparse
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

import probe_action_geometry as geometry
import probe_habitat_motion as motion
from screen_endpoints import STEP


def opportunities(distances, actions, radius):
    """distances[t] is the cached environment measurement before action t; distances[N] is terminal."""
    if not actions or len(distances) != len(actions) + 1 or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid trajectory or radius")
    if any(d is None or not math.isfinite(d) or d < 0 for d in distances):
        raise ValueError("Opportunity summaries require a complete finite geodesic trace")
    if 0 in actions[:-1]:
        raise ValueError("STOP precedes the final decision")
    intervals = []
    start = None
    for t, d in enumerate(distances[:-1]):
        if d < radius and start is None:
            start = t
        if d >= radius and start is not None:
            intervals.append([start, t - 1])
            start = None
    if start is not None:
        intervals.append([start, len(actions) - 1])
    lengths = [b - a + 1 for a, b in intervals]
    pre, post = distances[-2] < radius, distances[-1] < radius
    stopped_inside = actions[-1] == 0 and pre
    total = sum(lengths)
    return dict(intervals=intervals, ever_inside=bool(intervals), first_step=intervals[0][0] if intervals else None,
                last_step=intervals[-1][1] if intervals else None, total_inside=total, window_count=len(intervals),
                return_count=max(0, len(intervals)-1), longest_window=max(lengths, default=0),
                terminal_suffix=lengths[-1] if pre else 0, stopped_inside=stopped_inside,
                stop_opportunity_ordinal=total if stopped_inside else None,
                stop_window_ordinal=len(intervals) if stopped_inside else None,
                final_pre_inside=pre, final_post_inside=post,
                final_transition=("inside" if pre else "outside") + "_to_" + ("inside" if post else "outside"))


def parse_steps(portion, row):
    steps = []
    stats_ok = False
    last = int(row["stdout_stats_line"])
    for line, raw in portion:
        raw = raw.strip()
        if raw.startswith(b"Step:"):
            m = STEP.fullmatch(raw)
            if not m or int(m[1]) != len(steps) or int(m[3]) not in range(6):
                raise ValueError(f"Invalid historical decision at line {line}")
            steps.append((m[2].decode("ascii"), int(m[3]), line))
        if raw.startswith(b"episode_stats:"):
            if line != last:
                raise ValueError(f"Unexpected episode boundary at line {line}")
            stats_ok = ast.literal_eval(raw.split(b":", 1)[1].decode().strip()) == json.loads(row["metrics_json"])
    if (not stats_ok or len(steps) != int(row["action_print_count"]) or not steps
            or any(a == 0 for _, a, _ in steps[:-1])):
        raise ValueError("Incomplete/mismatched action sequence or historical endpoint")
    return steps


def grouped_steps(rows):
    """Read each original stdout once, and drain a corrupt interval before reading the next."""
    groups = defaultdict(list)
    for row in rows:
        groups[Path(row["stdout_path"])].append(row)
    for path, group in groups.items():
        ordered = sorted(group, key=lambda r: int(r["stdout_start_line"]))
        try:
            stream = path.open("rb")
        except OSError as exc:
            for row in ordered:
                yield row, None, str(exc)
            continue
        with stream:
            lines = enumerate(stream, 1)
            cursor = 1
            for row in ordered:
                first, last = int(row["stdout_start_line"]), int(row["stdout_stats_line"])
                if not cursor <= first <= last:
                    raise ValueError(f"Invalid or overlapping master index spans in {path}")
                part = itertools.islice(lines, first-cursor, last-cursor+1)
                cursor = last+1
                try:
                    steps = parse_steps(part, row)
                except (ValueError, SyntaxError, UnicodeError, OSError) as exc:
                    for _ in part:
                        pass
                    yield row, None, str(exc)
                else:
                    yield row, steps, None


@lru_cache(maxsize=None)
def run_config(stderr):
    flat, source = geometry.extract_config(stderr)
    return geometry.settings(stderr), flat, source


class EngineCache:
    """Reuse only the last historical scene/configuration, with no physics, renderer or sensors."""
    def __init__(self, hs):
        self.hs = hs
        self.engine = None
        self.key = None
        self.created = 0

    def get(self, row, episode, mesh, run, flat, config_sha):
        key = (row["source_root"], str(mesh), episode.get("scene_dataset_config", "default"), config_sha)
        if key == self.key:
            return self.engine
        self.close()
        cfg, _ = motion.create_config(self.hs, row, episode, mesh, run, flat)
        self.engine = self.hs.Simulator(cfg)
        if (cfg.sim_cfg.create_renderer or cfg.sim_cfg.requires_textures or cfg.sim_cfg.enable_physics
                or cfg.agents[0].sensor_specifications or not self.engine.pathfinder.is_loaded):
            self.close()
            raise ValueError("Required zero-sensor CPU geometry environment unavailable")
        self.key = key
        self.created += 1
        return self.engine

    def close(self):
        if self.engine is not None:
            self.engine.close()
        self.engine = self.key = None


def check_start(engine, episode):
    agent = engine.get_agent(0)
    initial = agent.get_state()
    initial.position, initial.rotation, initial.sensor_states = episode["start_position"], episode["start_rotation"], {}
    agent.set_state(initial, True)
    measured = agent.get_state()
    distance = float(np.linalg.norm(measured.position - np.asarray(episode["start_position"])))
    q = measured.rotation
    actual = np.asarray([q.x, q.y, q.z, q.w])
    target = np.asarray(episode["start_rotation"])
    q_error = float(min(np.linalg.norm(actual - target), np.linalg.norm(actual + target)))
    return distance, q_error


def measure_motion(hs, engine, actions, viewpoints):
    """Advance native motion and refresh DistanceToGoal in historical call order.

    Habitat-Sim retains one MultiGoalShortestPath per episode. A return to an
    exactly repeated coordinate still refreshes it if movement since the last
    query exceeds the Habitat-Lab position tolerance.
    """
    path = hs.MultiGoalShortestPath()
    path.requested_ends = np.asarray(viewpoints, dtype=np.float32)
    agent = engine.get_agent(0)
    poses, distances = [], []
    last_query = None
    for state in range(len(actions) + 1):
        if state and actions[state - 1] in (1, 2, 3):
            agent.act(actions[state - 1])
        pos = np.array(agent.get_state().position, dtype=np.float32, copy=True)
        if not np.isfinite(pos).all():
            raise ValueError("Nonfinite native agent position")
        if last_query is None or not np.allclose(last_query, pos, atol=1e-4):
            path.requested_start = pos
            engine.pathfinder.find_path(path)
            # HabitatSim.geodesic_distance reads the request object's result.
            raw_distance = float(path.geodesic_distance)
            value = raw_distance if math.isfinite(raw_distance) and raw_distance >= 0 else None
            last_query = pos
        poses.append(pos)
        distances.append(value)
    return np.asarray(poses, dtype=np.float32), distances


def replay(hs, engines, row, steps, r, tolerance):
    modes, actions, lines = map(list, zip(*steps))
    m = json.loads(row["metrics_json"])
    post = float(m["distance_to_goal"])
    pre = post + float(m["distance_to_goal_reward"])
    stderr = Path(row["provenance_path"]).with_name("stderr.log")
    run, flat, cfg_source = run_config(stderr)
    radius = float(flat["habitat.task.measurements.success.success_distance"])
    budget = int(flat["habitat.environment.max_episode_steps"])
    if (not all(math.isfinite(v) for v in (radius, post, pre)) or radius <= 0 or budget < len(actions)
            or m["success"] != r["success"] or m["traveled_stairs"] not in (0, 1)):
        raise ValueError("Inconsistent runtime protocol, reference metrics or budget")
    r.update(radius_m=radius, max_episode_steps=budget, final_action=actions[-1], final_mode=modes[-1],
             final_stdout_lf=lines[-1], logged_pre_m=pre, logged_post_m=post, logged_traveled_stairs=bool(m["traveled_stairs"]),
             logged_policy_stop_called=m.get("stop_called"), at_budget=len(actions) == budget,
             actions_sha256=hashlib.sha256(bytes(actions)).hexdigest(), config_sha256=cfg_source["extracted_block_sha256"])
    episode, mesh, goals_key, groups, dataset_sha = geometry.episode_geometry(row, run)
    engine = engines.get(row, episode, mesh, run, flat, r["config_sha256"])
    position_error, q_error = check_start(engine, episode)
    poses, distances = measure_motion(hs, engine, actions, np.concatenate([v for _, _, v in groups]))
    before, after = distances[-2:]
    pre_error = None if before is None else before-pre
    post_error = None if after is None else after-post
    height = float(np.ptp(poses[:, 1]))
    # Habitat accumulates the Euclidean displacement of the agent base after each action.
    path_length = sum(float(np.linalg.norm(b - a)) for a, b in zip(poses, poses[1:]))
    start_info = float(row["initial_geodesic_distance"])
    r.update(goals_key=goals_key, dataset_sha256=dataset_sha, episode_row_sha256=row["dataset_row_sha256"],
             cached_distance_trace_m=distances,
             start_position_error_m=position_error, start_rotation_quaternion_error=q_error,
             start_info_distance_m=start_info, replay_start_distance_m=distances[0],
             start_info_delta_m=None if distances[0] is None else distances[0]-start_info,
             replay_pre_m=before, replay_post_m=after, pre_error_m=pre_error, post_error_m=post_error,
             height_range_m=height, replay_traveled_stairs=height > 0.9, replay_path_length_m=path_length,
             unknown_state_count=distances.count(None))
    checks = dict(start_pose=position_error <= 1e-5 and q_error <= 1e-5,
                  pre_distance=pre_error is not None and abs(pre_error) < tolerance,
                  post_distance=post_error is not None and abs(post_error) < tolerance,
                  pre_radius_side=before is not None and (before < radius) == (pre < radius),
                  post_radius_side=after is not None and (after < radius) == (post < radius),
                  stairs=r["replay_traveled_stairs"] == r["logged_traveled_stairs"],
                  logged_stop_outcome=(actions[-1] == 0 and post < radius) == bool(r["success"]))
    r["checks"] = checks
    if not all(checks.values()):
        r["status"] = "unaligned"
    elif r["unknown_state_count"]:
        r["status"] = "unknown_distance"
    else:
        summary = opportunities(distances, actions, radius)
        summary["boundaries"] = [dict(first_mode=modes[a], first_action=actions[a], first_stdout_lf=lines[a],
                                      last_mode=modes[b], last_action=actions[b], last_stdout_lf=lines[b])
                                 for a, b in summary["intervals"]]
        summary["min_pre_m"] = min(distances[:-1])
        summary["min_pre_step"] = distances[:-1].index(summary["min_pre_m"])
        r.update(status="aligned", opportunities=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--selection", type=Path, help="Optional pre-existing CSV with unique episode_uid values")
    p.add_argument("--tolerance-m", type=float, default=0.01)
    args = p.parse_args()
    if not math.isfinite(args.tolerance_m) or args.tolerance_m <= 0:
        p.error("Expected positive finite distance tolerance")
    import habitat_sim as hs
    if hs.__version__.split("+")[0] != "0.2.5":
        raise ValueError(f"Expected historical Habitat-Sim 0.2.5, got {hs.__version__}")
    rows = geometry.read_csv(args.index)
    ids = {r["episode_uid"] for r in rows}
    if not rows or len(ids) != len(rows) or "" in ids:
        raise ValueError("Master index must contain unique episode IDs")
    if args.selection:
        selection = geometry.read_csv(args.selection)
        selected = {r["episode_uid"] for r in selection}
        if not selected or len(selected) != len(selection) or not selected <= ids:
            raise ValueError("Invalid episode selection")
        rows = [r for r in rows if r["episode_uid"] in selected]
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = [args.index, Path(__file__), Path(geometry.__file__), Path(motion.__file__),
              Path(__file__).with_name("screen_endpoints.py"), Path(__file__).with_name("runtime_summary.py")]
    if args.selection:
        inputs.append(args.selection)
    meta = dict(selection=str(args.selection) if args.selection else None, expected=len(rows),
                python=sys.executable, numpy_version=np.__version__, habitat_sim_version=hs.__version__,
                habitat_sim_path=hs.__file__, tolerance_m=args.tolerance_m, strict_radius=True,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), physics=False, sensors=0,
                input_sha256={str(path): geometry.checksum(path) for path in inputs})
    (args.out/"run.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    engines, counts = EngineCache(hs), Counter()
    started = time.monotonic()
    complete = 0
    try:
        with (args.out/"episodes.jsonl").open("x", encoding="utf-8") as f:
            for row, steps, error in grouped_steps(rows):
                rec = dict(episode_uid=row["episode_uid"], scene_id=row["scene_id"], target_category=row["target_category"],
                           success=int(row["success"]), action_count=int(row["action_print_count"]),
                           stdout_path=row["stdout_path"], stdout_start_line=int(row["stdout_start_line"]),
                           stdout_stats_line=int(row["stdout_stats_line"]), opportunities=None,
                           cached_distance_trace_m=None, status="probe_failed")
                try:
                    if error:
                        raise ValueError(error)
                    replay(hs, engines, row, steps, rec, args.tolerance_m)
                except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, AttributeError) as exc:
                    rec["error"] = f"{type(exc).__name__}: {exc}"
                    engines.close()
                print(json.dumps(rec, allow_nan=False), file=f, flush=True)
                counts[rec["status"]] += 1
                complete += 1
                if complete % 50 == 0 or complete == len(rows):
                    print(f"{complete}/{len(rows)} {dict(counts)} elapsed_s={time.monotonic()-started:.1f}", flush=True)
    finally:
        engines.close()
    if complete != len(rows):
        raise RuntimeError("Incomplete episode accounting")
    summary = dict(expected=len(rows), completed=complete, status_counts=counts, created_engines=engines.created,
                   wall_seconds=time.monotonic()-started, output_sha256=geometry.checksum(args.out/"episodes.jsonl"))
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
