"""Pair the deployed couch map write with the same write without its <1 m early return."""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    a = parser.parse_args()
    deployed = Path("/home/zyq/BeliefMapNav-repro/c9800d0-gpu0-vqa-v2-fa7d56b")
    hist = a.root / "experiments/aa_wave1_20261203_01/arms/ep83_A0/historical_runtime.json"
    sys.path[:] = [str(deployed), *filter(None, json.loads(hist.read_text())["paths"])]
    import cv2
    import numpy as np
    from depth_camera_filtering import filter_depth
    from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap as Mapper
    from vlfm.utils.geometry_utils import get_fov
    actual = Mapper.update_map
    digest = hashlib.sha256(Path(inspect.getfile(actual)).read_bytes()).hexdigest()
    assert digest == "28640b5c2193419cba994608d833a1f5e11d120c42642dd45d89edcf92e81066"
    tree = ast.parse(textwrap.dedent(inspect.getsource(actual)))
    gate, = [n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == "dist < 1.0"]
    assert len(gate.body) == 1 and isinstance(gate.body[0], ast.Return) and not gate.orelse
    gate.body = [ast.Pass()]
    ns = actual.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree), "<isolated_one_gate>", "exec"),ns)
    changed = ns["update_map"]
    report = json.loads((a.run/"perception/results.json").read_text())
    config = report["depth"]
    low, high, fx = (config[k] for k in ("min_depth", "max_depth", "focal"))
    t262 = next(r for r in report["results"] if r["name"]=="history_262")
    b, = t262["admissions"]
    assert not b["policy_too_offset"]
    mask = (cv2.imread(str(a.run/"perception"/b["mask"]),cv2.IMREAD_GRAYSCALE)>0).astype(np.uint8)
    assert hashlib.sha256(mask.tobytes()).hexdigest()==b["mask_sha256"]
    with np.load(a.run/"views/history_262.npz") as frame:
        depth = frame["depth"].squeeze()
    depth = filter_depth((depth.clip(low,high)-low)/(high-low),blur_type=None)
    trials = []
    for seed in range(5):
        t = {"seed":seed}
        for method, arm in [(actual,"original"),(changed,"bypass")]:
            m=Mapper(config["erosion"]); m.reset()
            np.random.seed(seed)
            method(m,"couch",depth,mask,np.eye(4),low,high,fx,fx)
            m.update_explored(np.eye(4),high,get_fov(fx,config["width"]))
            t[arm+"_count"] = len(m.clouds.get("couch",[]))
            if arm=="bypass":
                t["goal_xy"] = m.get_best_object("couch",np.zeros(2)).tolist() if m.has_object("couch") else None
        assert t["original_count"] == b["trials"][seed]["stored_after_clear"]
        trials.append(t)
    with (a.run/"gate_only.json").open("x") as dest:
        json.dump(dict(view="history_262", original_map_sha256=digest, mask=b["mask_sha256"],
                       change="Only the return under dist < 1.0 is suppressed in an in-memory copy",
                       trials=trials),dest,indent=2)
    print(trials)


if __name__=="__main__":
    main()
