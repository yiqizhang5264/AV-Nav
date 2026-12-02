"""Audit resolved navigation configs and logged VQA format fallbacks in completed episodes."""

import argparse
import ast
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import yaml


MARKER = b"Unparseable VQA response; treating as no:"
CONFIG_START = re.compile(rb"\benv config:\s*(habitat_baselines:\s*)$")
CONFIG_END = re.compile(rb"\bInitializing dataset\b")
CONFIG_LIMIT = 8 * 1024 * 1024
ALLOWED = (
    "habitat.seed", "habitat.environment.max_episode_steps",
    "habitat.environment.iterator_options.shuffle", "habitat.environment.iterator_options.max_scene_repeat_steps",
    "habitat.dataset.type", "habitat.dataset.split", "habitat.simulator.type", "habitat.simulator.forward_step_size",
    "habitat.simulator.turn_angle", "habitat.simulator.tilt_angle", "habitat.simulator.agents.main_agent.radius",
    "habitat.simulator.agents.main_agent.height", "habitat.task.measurements.distance_to_goal.distance_to",
    "habitat.task.measurements.success.success_distance", "habitat.task.actions.look_down.tilt_angle",
    "habitat.task.actions.look_up.tilt_angle", "habitat_baselines.rl.policy.name",
    "habitat_baselines.rl.policy.use_vqa", "habitat_baselines.rl.policy.coco_threshold",
    "habitat_baselines.rl.policy.non_coco_threshold", "habitat_baselines.rl.policy.pointnav_stop_radius",
    "habitat_baselines.rl.policy.min_obstacle_height", "habitat_baselines.rl.policy.max_obstacle_height",
    "habitat_baselines.rl.policy.agent_radius", "habitat_baselines.rl.policy.object_map_erosion_size",
    "habitat_baselines.rl.policy.obstacle_map_area_threshold", "habitat_baselines.num_environments",
    "habitat_baselines.torch_gpu_id", "habitat_baselines.test_episode_count", "habitat_baselines.eval.split",
    "habitat_baselines.eval.video_option",
)
CAMERA = "habitat.simulator.agents.main_agent.sim_sensors."
ALLOWED += tuple(CAMERA + sensor + "." + key for sensor in ("rgb_sensor", "depth_sensor")
                 for key in ("width", "height", "hfov", "position", "min_depth", "max_depth"))
SYMBOL = re.compile(r"[A-Za-z0-9_.-]{1,100}\Z")
MISSING = object()


def flat_values(node, prefix=""):
    if isinstance(node, dict) and node:
        for name, value in node.items():
            key = str(name)
            if not SYMBOL.fullmatch(key):
                raise ValueError("Unexpected configuration key syntax; raw field names withheld")
            yield from flat_values(value, f"{prefix}.{key}" if prefix else key)
    else:
        yield prefix, node


def extract_config(path):
    lines = []
    start = end = None
    size = 0
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            match = CONFIG_START.search(raw)
            if match:
                if start is not None:
                    raise ValueError(f"Repeated resolved config at {path}:{number}")
                start = number
                lines.append(b"habitat_baselines:\n")
                continue
            if start is None:
                continue
            if CONFIG_END.search(raw):
                end = number - 1
                break
            lines.append(raw)
            size += len(raw)
            if size > CONFIG_LIMIT:
                raise ValueError(f"Unterminated or oversized config at {path}:{start}")
    if start is None or end is None:
        raise ValueError(f"Resolved configuration boundary missing in {path}")
    block = b"".join(lines)
    try:
        config = yaml.safe_load(block)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = start + mark.line if mark else start
        raise ValueError(f"YAML parse failure at {path}:{location}; config content withheld") from None
    if not isinstance(config, dict) or not all(isinstance(config.get(k), dict) for k in ("habitat_baselines", "habitat")):
        raise ValueError(f"Incomplete top-level navigation config at {path}:{start}")
    return dict(flat_values(config)), dict(path=str(path), first_line=start, last_line=end,
                                          extracted_block_sha256=hashlib.sha256(block).hexdigest())


def disclosed(value):
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, str) and SYMBOL.fullmatch(value):
        return value
    if isinstance(value, list) and len(value) <= 8 and all(type(v) in (int, float) and math.isfinite(v) for v in value):
        return value
    if isinstance(value, list) and all(isinstance(v, str) and v in ("disk", "tensorboard") for v in value):
        return value
    return "[withheld]"


def scan_stdout(path, rows):
    ordered = sorted(rows, key=lambda r: int(r["stdout_start_line"]))
    spans = [(int(r["stdout_start_line"]), int(r["stdout_stats_line"])) for r in ordered]
    if any(a < 1 or a > b for a, b in spans) or any(b >= c for (_, b), (c, _) in zip(spans, spans[1:])):
        raise ValueError(f"Overlapping or invalid episode boundaries in {path}")
    current = 0
    hits = defaultdict(list)
    outside = []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for n, raw in enumerate(stream, 1):
            digest.update(raw)
            inside = current < len(spans) and spans[current][0] <= n <= spans[current][1]
            # tqdm may prefix an application line with a progress bar and CR.
            # Keep its original LF line number even when CR separates messages.
            for segment in raw.split(b"\r"):
                if not segment.lstrip().startswith(MARKER):
                    continue
                if inside:
                    hits[ordered[current]["episode_uid"]].append(n)
                else:
                    outside.append(n)
            if inside and n == spans[current][1]:
                label = b"episode_stats:"
                terminal = raw.lstrip()
                if not terminal.startswith(label):
                    raise ValueError(f"Completed endpoint marker missing at {path}:{n}")
                if "success" in ordered[current]:
                    try:
                        success = ast.literal_eval(terminal[len(label):].decode().strip())["success"]
                        matches = float(success) == float(ordered[current]["success"])
                    except (ValueError, SyntaxError, KeyError, TypeError, UnicodeDecodeError):
                        matches = False
                    if not matches:
                        raise ValueError(f"Indexed outcome disagrees with stdout at {path}:{n}")
                current += 1
    if current != len(ordered):
        raise ValueError(f"Truncated stdout at {path}")
    return hits, dict(stdout_sha256=digest.hexdigest(), excluded_marker_lines=outside)


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def summarize(rows):
    records = []
    for dimensions in ((), ("version",), ("source_group",), ("target_category",), ("scene_id",),
                       ("scene_id", "target_category"), ("version", "scene_id", "target_category"),
                       ("failure_reason",)):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[key] for key in dimensions)].append(row)
        for group, members in sorted(groups.items()):
            n = len(members)
            successes = sum(r["success"] for r in members)
            hit = [r for r in members if r["marker_count"]]
            spl = [r["spl"] for r in members if r["spl"] is not None]
            records.append(dict(
                grouping="+".join(dimensions) or "all", version="", source_group="", scene_id="",
                target_category="", failure_reason="", episodes=n, success=successes, failed=n-successes,
                sr=successes/n, spl_n=len(spl), mean_spl=sum(spl)/len(spl) if spl else None,
                marker_calls=sum(r["marker_count"] for r in members), marked_episodes=len(hit),
                marked_success=sum(r["success"] for r in hit), marked_failed=sum(1-r["success"] for r in hit),
            ))
            records[-1].update(zip(dimensions, group))
    return records


def run(index, out):
    with index.open(encoding="utf-8-sig", newline="") as stream:
        index_rows = list(csv.DictReader(stream))
    uids = [r["episode_uid"] for r in index_rows]
    if not uids or "" in uids or len(set(uids)) != len(uids):
        raise ValueError("Empty/duplicate episode identity in master index")
    by_file = defaultdict(list)
    for r in index_rows:
        by_file[r["stdout_path"]].append(r)
    attempts, configs, episodes = [], [], []
    for filename, rows in sorted(by_file.items()):
        stdout = Path(filename)
        flat, meta = extract_config(stdout.with_name("stderr.log"))
        configs.append(flat)
        hit, log_info = scan_stdout(stdout, rows)
        versions = {(r.get("suite_av_nav_commit_recorded", ""), r.get("adapter_commit_recorded", ""),
                     r.get("policy_sha256", ""), r.get("policy_sha256_inferred", ""), r.get("source_root", "")) for r in rows}
        if len(versions) != 1:
            raise ValueError(f"Ambiguous version for {filename}")
        suite, adapter, policy, inferred, root = versions.pop()
        if re.fullmatch("[0-9a-fA-F]{64}", policy):
            policy_id = "recorded-" + policy
        elif re.fullmatch("[0-9a-fA-F]{64}", inferred):
            policy_id = "inferred-" + inferred
        else:
            policy_id = "unrecorded-policy"
        version = "/".join((suite or "unknown-suite", adapter or "unknown-adapter", policy_id, Path(root).name or "unknown-root"))
        attempts.append(dict(stdout_path=filename, version=version, completed_episodes=len(rows),
                             **meta, **log_info, navigation_parameters={k: disclosed(flat[k]) for k in ALLOWED if k in flat},
                             absent_navigation_parameters=[k for k in ALLOWED if k not in flat]))
        for r in rows:
            success = float(r["success"])
            if success not in (0., 1.):
                raise ValueError("Invalid indexed episode outcome")
            spl = json.loads(r["metrics_json"]).get("spl")
            if spl is not None and (not isinstance(spl, (float, int)) or not math.isfinite(spl) or not 0 <= spl <= 1):
                raise ValueError("Invalid indexed SPL")
            lines = hit.get(r["episode_uid"], [])
            episodes.append(dict(episode_uid=r["episode_uid"], scene_id=r["scene_id"], target_category=r["target_category"],
                                 source_group=r["source_group"], version=version, success=int(success), spl=spl,
                                 failure_reason=r["failure_reason"], stdout_path=filename, marker_count=len(lines),
                                 marker_lf_lines=",".join(map(str, lines))))
    difference_keys = []
    for key in sorted(set().union(*(d.keys() for d in configs))):
        values = [d.get(key, MISSING) for d in configs]
        if any(type(v) is not type(values[0]) or v != values[0] for v in values[1:]):
            difference_keys.append(key)
    totals = summarize(episodes)
    result = dict(master_index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(), pyyaml_version=yaml.__version__,
                  config_comparison="All leaf values compared across attempts. Lists are compared as complete values. Only differing key names are released.",
                  version_definition="Recorded suite AV-Nav commit / adapter commit / policy SHA256 with recorded or inferred evidence qualifier / execution root basename. Historical weights are not inferred.",
                  marker_scope="Exact emitted v2 rejection prefix, inside completed LF-delimited episode spans. An unmarked episode or a version without this message cannot establish absence of malformed VQA outputs. Outcomes are descriptive, not attributed to the parser.",
                  differing_config_keys=difference_keys, attempts=attempts)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config_summary.json", result)
    write_csv(out / "episode_parser_events.csv", episodes)
    write_csv(out / "group_statistics.csv", totals)
    print(json.dumps(totals[0], ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("out", type=Path, help="new output directory")
    args = parser.parse_args()
    run(args.index, args.out)
