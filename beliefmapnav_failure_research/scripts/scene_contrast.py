"""Descriptive success/failure contrasts on common support; cluster bootstrap by scene."""
import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def percentile(sorted_values, q):
    x = (len(sorted_values) - 1) * q
    i = int(x)
    return sorted_values[i] + (x-i)*(sorted_values[math.ceil(x)]-sorted_values[i])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = read(args.index)
    events = read(args.observations)
    flags = {s["episode_uid"]: int(s["map_positive_stair_approach_steps"]) > 0 for s in events}
    if len(flags) != len(events) or len(rows) != len(flags) or {r["episode_uid"] for r in rows} != flags.keys():
        raise ValueError("Identity mismatch")
    strata = defaultdict(Counter)
    scenes = sorted({r["scene_id"] for r in rows})
    for r in rows:
        d = float(r["initial_geodesic_distance"])
        if not math.isfinite(d) or d < 0:
            raise ValueError("Invalid starting distance")
        version = r["policy_sha256"] if r["policy_sha256_basis"] == "suite_manifest" else r["policy_sha256_inferred"]
        key = (r["scene_id"], r["target_category"], version, 0 if d < 5 else (1 if d < 10 else 2))
        success = int(r["success"])
        strata[key]["n", success] += 1
        strata[key]["observed", success] += flags[r["episode_uid"]]
    scene_sums = defaultdict(Counter)
    covered = Counter()
    for key, counts in strata.items():
        nf, ns = counts["n", 0], counts["n", 1]
        if not nf or not ns:
            continue
        weight = nf+ns
        scene_sums[key[0]]["weight"] += weight
        for g in (0, 1):
            scene_sums[key[0]][g] += weight*counts["observed", g]/counts["n", g]
            covered[g] += counts["n", g]
    def contrast(draw):
        w = sum(scene_sums[s]["weight"] for s in draw)
        if not w:
            return None
        return tuple(sum(scene_sums[s][g] for s in draw)/w for g in (0, 1))
    f, s = contrast(scenes)
    rng = random.Random(20261202)
    boot = []
    for _ in range(5000):
        pair = contrast(rng.choices(scenes, k=len(scenes)))
        if pair is not None:
            boot.append(100*(pair[0]-pair[1]))
    boot.sort()
    output = {
        "outcome": "map-positive message and get_close_to_stair choice in the same printed decision cycle",
        "strata": "scene, raw target class, policy hash (inferred for early), starting geodesic distance [0,5), [5,10), [10,infinity)",
        "estimand": "difference in printed-event prevalence between failure and success, using pooled stratum sizes on common support",
        "failures_covered": covered[0], "successes_covered": covered[1], "total_strata": len(strata),
        "common_strata": sum(bool(c['n',0] and c['n',1]) for c in strata.values()),
        "failure_standardized_prevalence": f, "success_standardized_prevalence": s,
        "difference_pp": 100*(f-s), "cluster_percentile_interval95_pp": [percentile(boot, q) for q in (.025,.975)],
        "scenes": len(scenes), "bootstrap_seed": 20261202, "valid_bootstraps": len(boot),
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [args.index,args.observations]},
    }
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(json.dumps(output))


if __name__ == "__main__":
    main()
