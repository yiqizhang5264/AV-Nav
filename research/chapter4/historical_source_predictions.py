"""Apply the sealed four geometry scores to measured historical cue states and three robot action plans."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np


FROZEN_GEOMETRY = "6438ff4073d8cbbb0248df9ca4708b6b62a0df0512eee9ee14bf9e2276d9ccd0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compute(args):
    if sha(args.frozen_geometry.read_bytes()) != FROZEN_GEOMETRY:
        raise ValueError("Frozen geometry source changed")
    sys.path.insert(0, str(args.frozen_geometry.parent))
    spec = importlib.util.spec_from_file_location("frozen_geometry", args.frozen_geometry)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    import source_views
    source_views.np = np  # Renderer-free use of the pinned projection function.

    registry = json.loads(args.registration.read_bytes())
    selected = {r["uid"] for r in registry["chosen"]}
    rows = {}
    for parent in args.runs:
        for file in sorted(parent.glob("*/pre_forks.json")):
            pre = json.loads(file.read_bytes())
            uid = pre["uid"]
            if uid not in selected or uid in rows:
                raise ValueError("Candidate belongs to a duplicate or unregistered episode")
            plans = {"stay": [], **pre["plans"]}
            if set(plans) != {"stay", "direct", "offset_left", "offset_right"}:
                raise ValueError("Unexpected physical plan")
            with np.load(file.parent/"source.npz", allow_pickle=False) as source:
                depth = source["depth"]
                mask = source["predicted_mask"].astype(bool)
            if sha(mask.tobytes()) != pre["source_mask_sha"]:
                raise ValueError("Source segmentation does not match pre-fork file")
            # Only replace the enumeration function. Ray scoring, tie resolution and
            # nominal action-to-camera transform remain exactly those of the sealed model.
            score = types.FunctionType(model.score.__code__, {**model.score.__globals__,
                "view_plans": lambda depth, mask, extended: plans}, model.score.__name__)
            pred = score(depth, mask, True)
            measured = source_views.projected_scores(depth, mask, plans)
            pred["choices"]["measured_support"] = min(measured, key=lambda k: (-measured[k], len(plans[k]), k))
            rows[uid] = dict(source_t=pre["t"], source_rgb_sha=pre["source_rgb_sha"],
                             mask_sha=pre["source_mask_sha"], source_depth_sha=sha(depth.tobytes()),
                             commands_sha=sha(file.read_bytes()), measured_support=measured, **pred)
    out = dict(schema=1, method_sha=FROZEN_GEOMETRY, registration_sha=sha(args.registration.read_bytes()),
               primary="consistent_novelty_per_cost", total=len(selected), scored=len(rows), rows=rows,
               unscored=sorted(selected-set(rows)), implementation=sha(Path(__file__).read_bytes()))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen_geometry", "registration", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    compute(parser.parse_args())

