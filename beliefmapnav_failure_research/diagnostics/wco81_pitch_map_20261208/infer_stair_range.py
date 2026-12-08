"""Recover an unchanged stair centroid from the original logger's distance differences."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import sys

import habitat_sim as hs
import numpy as np
from scipy.optimize import least_squares


def recover(root, trace_path, out):
    sys.path[:0] = [str(root / "scripts"), str(root / "diagnostics/room_search_20261208")]
    import probe_action_geometry as geo
    import probe_habitat_motion as motion
    from replay_full_opportunities import run_config
    from audit_route_camera import policy_xy

    trace = json.loads(trace_path.read_text())
    with (root / "data/episode_master_index.csv").open() as stream:
        row, = [r for r in csv.DictReader(stream) if r["episode_uid"] == trace["uid"]]
    run, flat, _ = run_config(Path(row["provenance_path"]).with_name("stderr.log"))
    ep, mesh, _, _, _ = geo.episode_geometry(row, run)
    cfg, _ = motion.create_config(hs, row, ep, mesh, run, flat)
    with hs.Simulator(cfg) as engine:
        poses = motion.run_motion(engine, ep, geo.read_actions(row))
    xy = np.array([policy_xy(ep, pos) for pos in poses])
    # t437 exceeded 0.3m and zeroed the counter. t438 stores the next reference distance.
    logs = {r["t"]: r for r in trace["nonprogress"]}
    assert logs[437]["delta"] > 0.3 and 438 not in logs
    steps = np.arange(439, 496)
    assert all(logs[t]["count"] == 1 and logs[t]["delta"] <= 0.3 for t in steps)
    measured = np.array([logs[t]["delta"] for t in steps])
    rings = [r["centre_xy"] for r in trace["stair_frontiers"] if 438 <= r["t"] <= 495]
    assert len(rings) == 58 and len(set(map(tuple, rings))) == 1
    ringx, ringy = rings[0]
    # Drawing the positive indices truncates the two floats individually towards zero.
    lo = np.array([ringy-500, 500-ringx-1]) / 20
    hi = lo + 1 / 20

    def residual(goal):
        actual = np.linalg.norm(xy[steps]-goal, axis=1)
        reference = np.linalg.norm(xy[438]-goal)
        return np.abs(actual-reference)-measured

    # Multiple starts address the kinks introduced by the logger's absolute value.
    fits = [least_squares(residual, lo+(hi-lo)*offset, bounds=(lo,hi), gtol=1e-14,
                          xtol=1e-14, ftol=1e-14)
            for offset in map(np.array, product((0.1,0.5,0.9), repeat=2))]
    best = min(fits, key=lambda f: np.linalg.norm(f.fun))
    err = np.abs(residual(best.x))
    if max(err) > 1e-5:
        raise ValueError("Stair range model failed to predict the archived readings")
    ranges = np.linalg.norm(xy[steps]-best.x, axis=1)
    result = dict(uid=trace["uid"], anchor=438, first=439, last=495, observations=len(steps),
                  distinct_body_positions=len(set(map(tuple,xy[steps]))), estimated_frontier_xy=best.x.tolist(),
                  pixel_xy=(500 + np.array([-best.x[1],best.x[0]])*20).tolist(),
                  max_delta_error_m=float(max(err)), rms_delta_error_m=float(np.sqrt(np.mean(err**2))),
                  min_range_m=float(min(ranges)), closest_steps=steps[np.isclose(ranges,min(ranges),atol=1e-6)].tolist(),
                  range_at_448_m=float(ranges[np.flatnonzero(steps==448)[0]]),
                  details=[dict(t=int(t),robot_xy=pos.tolist(),range_m=float(d),printed_change_m=float(v))
                           for t,pos,d,v in zip(steps,xy[steps],ranges,measured)])
    with out.open("x") as stream:
        json.dump(result,stream,indent=1)
    print({k:v for k,v in result.items() if k!="details"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","trace","output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    recover(args.root.resolve(),args.trace.resolve(),args.output)
