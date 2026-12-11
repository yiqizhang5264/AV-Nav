"""Change only the point reduction in the archived ep42 one-step virtual scans."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scan", type=Path, help="Archive of 16 official rasterized surface scans")
    ap.add_argument("observed", type=Path, help="GP input.npz from t262")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    ranks_file = args.scan / "geometry_ranks.json"
    cameras_file = args.scan / "cameras.json"
    saved = json.loads(ranks_file.read_bytes())
    cameras = json.loads(cameras_file.read_bytes())
    ground_index = [i for i, cam in enumerate(cameras) if not cam["name"].startswith("sphere_")]
    names = [cameras[i]["name"] for i in ground_index]
    shapes = [(cameras[i]["height"], cameras[i]["width"]) for i in ground_index]
    assert set(shapes) == {(48, 64)}
    nrays = 48 * 64
    expected = {row["name"]: row["samples"] for row in saved["groups"]["ground"]}
    assert set(expected) == set(names)
    with np.load(args.observed) as obs:
        tree = cKDTree(obs["points"])
    files = {"observed": sha(args.observed), "prior_score": sha(ranks_file), "cameras": sha(cameras_file)}
    assert files["observed"] == saved["source_input_sha"]
    n = np.zeros((16, len(names)), dtype=int)
    sums = np.zeros(n.shape)
    maxdiff = 0.
    for s in range(16):
        path = args.scan / f"scan_{s:02d}.npz"
        files[path.name] = sha(path)
        assert files[path.name] == saved["samples"][s]["scan_sha"]
        with np.load(path) as scan:
            assert scan["names"].tolist() == [c["name"] for c in cameras]
            pts, offsets = scan["points"], scan["offsets"]
        for k, i in enumerate(ground_index):
            p = pts[offsets[i]:offsets[i+1]]
            n[s,k] = len(p)
            reference = expected[names[k]][s]
            if not len(p):
                assert reference is None
                continue
            # Identical 0.01 Gaussian perturbation to the verified scan adapter.
            rng = np.random.default_rng([0,s,i])
            dist2 = tree.query(p + .01 * rng.standard_normal(p.shape))[0] ** 2
            sums[s,k] = dist2.sum()
            maxdiff = max(maxdiff, abs(dist2.mean()-reference))
    assert maxdiff < 1.e-8
    means = np.divide(sums, n, out=np.full(sums.shape, np.nan), where=n>0)
    eligible = (n>0).all(axis=0)
    winner = int(np.argmax(sums.mean(axis=0)))
    second = int(np.argsort(-sums.mean(axis=0))[1])
    left, right = names.index("left30"), names.index("right30")
    loo = Counter(names[np.argmax(np.delete(sums, s, axis=0).mean(axis=0))] for s in range(len(n)))
    deltas = sums[:,winner] - sums[:,second]
    detail = {}
    for k,name in enumerate(names):
        detail[name] = dict(hit_min=int(n[:,k].min()), hit_mean=float(n[:,k].mean()), hit_max=int(n[:,k].max()),
                            hit_fraction=float(n[:,k].mean()/nrays), hits_by_surface=n[:,k].tolist(),
                            released_per_hit=float(means[:,k].mean()) if eligible[k] else None,
                            sum_by_surface=sums[:,k].tolist(), per_image_sum=float(sums[:,k].mean()),
                            per_image_ray=float(sums[:,k].mean()/nrays))
    by_original = sorted((k for k in range(len(names)) if eligible[k]),key=lambda k:-means[:,k].mean())
    output = dict(input_hashes=files, episode="p53SfW6mjZe:42", start_t=262,
                  backend=saved["backend"], candidates=len(names), samples=16, rays_per_camera=nrays,
                  score_units="squared distance in normalized shape coordinates",
                  empty_policy="Original ineligible if any sample is empty. A literal empty sum is zero.",
                  reproduced_max_abs_difference=maxdiff,
                  ranks_hit_mean=[names[k] for k in by_original],
                  ranks_eq13_sum=[names[k] for k in np.argsort(-sums.mean(axis=0))],
                  sensitivity=dict(sum_winner_leave_one_out=dict(loo), winner=names[winner],
                                   runner_up=names[second], n_samples_winner_above_runner_up=int((deltas>0).sum()),
                                   paired_mean_margin=float(deltas.mean()), paired_mc_se=float(deltas.std(ddof=1)/4),
                                   n_posterior_surfaces_left30_sum_above_right30=int((sums[:,left]>sums[:,right]).sum()),
                                   n_posterior_surfaces_left30_hitmean_above_right30=int((means[:,left]>means[:,right]).sum())),
                  per_view=detail)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(output,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(output["sensitivity"]))


if __name__ == "__main__":
    main()
