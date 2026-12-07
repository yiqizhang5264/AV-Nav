"""Native, sensor-free replay of approach motion in the first count-21 windows."""
import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np


def run(root):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Explicitly disable GPUs for this sensor-free check.")
    sys.path.insert(0, str(root / "scripts"))
    import habitat_sim
    import probe_action_geometry as geom
    import replay_full_opportunities as replay

    triggers_path = root / "diagnostics/invalidation_stop_01/triggers.json"
    with (root / "data/episode_master_index.csv").open(encoding="utf-8") as stream:
        index = {r["episode_uid"]: r for r in csv.DictReader(stream)}
    triggers = {r["episode_uid"]: r for r in json.loads(triggers_path.read_text())}
    results = []
    engines = replay.EngineCache(habitat_sim)
    try:
        with gzip.open(root / "diagnostics/module_events_02/timeline.jsonl.gz", "rt") as stream:
            for line in stream:
                log = json.loads(line)
                uid = log["episode_uid"]
                if uid not in triggers:
                    continue
                row, trigger = index[uid], triggers[uid]
                t = trigger["step"]
                actions = [v["action"] for v in log["rows"]]
                if hashlib.sha256(bytes(actions)).hexdigest() != trigger["actions_sha256"]:
                    raise ValueError(f"Action mismatch {uid}")
                settings, flat, source = replay.run_config(Path(row["provenance_path"]).with_name("stderr.log"))
                ep, mesh, _, goals, ds = geom.episode_geometry(row, settings)
                if ds != trigger["goal_dataset_sha256"] or source["extracted_block_sha256"] != trigger["config_sha256"]:
                    raise ValueError(f"Geometry or config mismatch {uid}")
                sim = engines.get(row, ep, mesh, settings, flat, trigger["config_sha256"])
                if max(replay.check_start(sim, ep)) > 1e-5:
                    raise ValueError(f"Start mismatch {uid}")
                views = np.concatenate([v for _, _, v in goals])
                xyz, dist = replay.measure_motion(habitat_sim, sim, actions[:t], views)
                baseline = np.array([v["distance_m"] for v in log["rows"][:t+1]])
                error = float(np.max(np.abs(baseline - dist)))
                if error > 1e-5 or np.max(np.abs(xyz[-1] - trigger["stop_body_xyz"])) > 1e-5:
                    raise ValueError(f"Pose/metric mismatch {uid}")
                start = t - 21
                steps = np.linalg.norm(np.diff(xyz[start:t+1], axis=0), axis=1)
                moves = steps[np.array(actions[start:t]) == 1]
                results.append(dict(uid=uid, start=start, t=t, original_success=int(row["success"]),
                                    legal=bool(trigger["stop"]["success"]), max_trace_error=error,
                                    n_forward=len(moves), n_nearly_fixed_lt1cm=int(sum(moves < 0.01)),
                                    n_forward_translation_gt20cm=int(sum(moves > 0.2)),
                                    walked=float(steps.sum()), net_displacement=float(np.linalg.norm(xyz[t] - xyz[start]))))
    finally:
        engines.close()
    if set(triggers) != {r["uid"] for r in results}:
        raise ValueError("Incomplete native replay")
    return dict(habitat_sim=habitat_sim.__version__, triggers_sha256=hashlib.sha256(triggers_path.read_bytes()).hexdigest(),
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (Path(geom.__file__),Path(replay.__file__))},
                records=sorted(results,key=lambda r:r["uid"]))


if __name__ == "__main__":
    print("MEASUREMENT_JSON " + json.dumps(run(Path(sys.argv[1])), sort_keys=True))
