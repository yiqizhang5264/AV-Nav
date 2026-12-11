"""Classify simulated posterior scans with the public 40-way MSG control checkpoint."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pytorch3d.ops import sample_farthest_points


WEIGHT_HASH = "c7cce259f5735ba305d9eba9bbd18d1df03437275f0dc6e534cbebd9650bdc99"
CLASS_NAMES = ("airplane bathtub bed bench bookshelf bottle bowl car chair cone cup curtain desk door "
               "dresser flower_pot glass_box guitar keyboard lamp laptop mantel monitor night_stand "
               "person piano plant radio range_hood sink sofa stairs stool table tent toilet tv_stand "
               "vase wardrobe xbox").split()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, record):
    with path.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)


def model_inputs(batch, device):
    """Conform to upstream: random-start FPS, center XYZ, scale to unit sphere, retain normals."""
    lengths = torch.as_tensor([len(x) for x in batch], device=device)
    if lengths.min() < 1024:
        raise ValueError("This episode expects at least 1024 merged points for every view")
    packed = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
    xyz = packed[:, :, :3].contiguous()
    _, indices = sample_farthest_points(xyz, lengths=lengths, K=1024, random_start_point=True)
    sample = packed.gather(1, indices[:, :, None].expand(-1, -1, 6))
    centered = sample[:, :, :3] - sample[:, :, :3].mean(dim=1, keepdim=True)
    scale = centered.norm(dim=2, keepdim=True).amax(dim=1, keepdim=True)
    if not (scale > 0).all():
        raise ValueError("Degenerate complete cloud")
    return torch.cat((centered / scale, sample[:, :, 3:]), dim=2).transpose(1, 2).contiguous()


def read_clouds(path):
    with np.load(path, allow_pickle=False) as source:
        points, normals = source["points"], source["normals"]
        if points.shape != normals.shape or points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Invalid point/normal shape")
        merged = np.concatenate((points, normals), axis=1).astype("float32")
        if not np.isfinite(merged).all():
            raise ValueError("Nonfinite cloud")
        offsets = source["offsets"] if "offsets" in source else None
        names = source["names"].astype(str).tolist() if "names" in source else None
    if offsets is not None and (len(offsets) != len(names) + 1 or offsets[0] != 0 or
                                offsets[-1] != len(merged) or (np.diff(offsets) < 0).any()):
        raise ValueError("Invalid segmented scan")
    return merged, offsets, names


@torch.inference_mode()
def evaluate(args):
    sys.path.insert(0, str(args.official.resolve()))
    from bayesian_nbv.pointnet.pointnet2_cls_msg import PointNet2ClsMsg

    if sha256(args.checkpoint) != WEIGHT_HASH:
        raise ValueError("Checkpoint differs from the pinned public 40-way model")
    device = torch.device(args.device)
    net = PointNet2ClsMsg(num_class=40, normal_channel=True)
    weights = torch.load(args.checkpoint, map_location="cpu")
    net.load_state_dict(weights["model_state_dict"], strict=True)
    net = net.to(device).eval()
    observed_np, _, _ = read_clouds(args.observed)
    observed = torch.from_numpy(observed_np).to(device)
    torch.manual_seed(args.seed)
    current_log = net(model_inputs([observed], device))[0][0]
    current_p = current_log.exp()
    base = dict(weight_sha256=WEIGHT_HASH, observed_sha256=sha256(args.observed),
                observed_points=len(observed), seed=args.seed, device=str(device),
                torch=torch.__version__, weight_dataset="yanx27_modelnet40", num_classes=40,
                strict_state_dict=True, current_probability=current_p.cpu().tolist(),
                current_best=CLASS_NAMES[int(current_p.argmax())],
                current_sofa_probability=float(current_p[CLASS_NAMES.index("sofa")]))
    if args.sample is None:
        save(args.output, base)
        return
    clouds, offsets, names = read_clouds(args.scan)
    if names[:120] != [f"sphere_{i:03d}" for i in range(120)] or len(names) != len(set(names)):
        raise ValueError("Unexpected sphere camera set")
    outputs = [None] * len(names)
    probs_sofa = [None] * len(names)
    rng_seed = args.seed + 1000 * (args.sample + 1)
    torch.manual_seed(rng_seed)
    valid = np.flatnonzero(np.diff(offsets)).tolist()
    if args.ground_only:
        valid = [i for i in valid if i >= 120]
    for a in range(0, len(valid), args.batch_size):
        batch = []
        ids = valid[a:a + args.batch_size]
        for i in ids:
            scan = torch.from_numpy(clouds[offsets[i]:offsets[i + 1]]).to(device)
            xyz = scan[:, :3] + 0.01 * torch.randn_like(scan[:, :3])
            normals = scan[:, 3:] + 0.01 * torch.randn_like(scan[:, 3:])
            batch.append(torch.cat((torch.cat((xyz, normals), dim=1), observed), dim=0))
        future_log = net(model_inputs(batch, device))[0]
        cross_entropy = -(current_p * future_log).sum(dim=1)
        for i, ce, ps in zip(ids, cross_entropy.tolist(), future_log[:, CLASS_NAMES.index("sofa")].exp().tolist()):
            outputs[i] = ce
            probs_sofa[i] = ps
    base.update(sample=args.sample, sample_seed=rng_seed, batch_size=args.batch_size, ground_only=args.ground_only, names=names,
                scan_sha256=sha256(args.scan), ce=outputs, sofa_after_simulated_view=probs_sofa,
                ray_hits=np.diff(offsets).tolist(), added_simulated_noise_std=0.01)
    save(args.output, base)


def summarize(args):
    files = [args.score_dir / f"score_{j:02d}.json" for j in range(16)]
    rows = [json.loads(p.read_text()) for p in files]
    names = rows[0]["names"]
    if any(r["names"] != names or r["sample"] != j or r["current_probability"] != rows[0]["current_probability"]
           for j, r in enumerate(rows)):
        raise ValueError("Inputs disagree across posterior samples")
    ce = np.array([[float("-inf") if x is None else x for x in row["ce"]] for row in rows])
    groups = {}
    for label, indices in (("sphere", np.arange(120)), ("ground", np.arange(120, len(names)))):
        local = ce[:, indices]
        means = local.mean(axis=0)
        valid = np.flatnonzero(np.isfinite(means))
        ranked = valid[np.argsort(-means[valid], kind="stable")]
        ranking = [{"view": names[indices[i]], "mean_ce": means[i], "range_ce": [local[:, i].min(), local[:, i].max()]}
                   for i in ranked]
        loo = []
        for j in range(len(rows)):
            remaining = np.delete(local, j, axis=0).mean(axis=0)
            if np.isfinite(remaining).any():
                loo.append(names[indices[int(np.argmax(remaining))]])
        groups[label] = dict(total=len(indices), eligible=len(valid), ranking=ranking, leave_one_surface_out=Counter(loo),
                             missing_view_rule="any missing posterior scan -> negative infinity")
        if len(ranked) >= 2:
            gap = local[:, ranked[0]] - local[:, ranked[1]]
            groups[label]["paired_first_minus_second"] = dict(mean=float(gap.mean()), se=float(gap.std(ddof=1) / 4),
                                                              positive=int((gap > 0).sum()))
    result = dict(weight_sha256=WEIGHT_HASH, weight_dataset="external ModelNet40 MSG normals",
                  observed_sha256=rows[0]["observed_sha256"], current_best=rows[0]["current_best"],
                  current_sofa_probability=rows[0]["current_sofa_probability"], groups=groups,
                  scores_sha256=[sha256(p) for p in files])
    save(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    evaluate_p = sub.add_parser("score")
    for key in ("official", "checkpoint", "observed"):
        evaluate_p.add_argument("--" + key, type=Path, required=True)
    evaluate_p.add_argument("--scan", type=Path)
    evaluate_p.add_argument("--sample", type=int)
    evaluate_p.add_argument("--ground-only", action="store_true")
    evaluate_p.add_argument("--all-ground-samples", action="store_true",
                            help="Evaluate 16 scans in --scan directory and save all score files to --output directory")
    evaluate_p.add_argument("--seed", type=int, default=0)
    evaluate_p.add_argument("--device", default="cuda")
    evaluate_p.add_argument("--batch-size", type=int, default=8)
    report_p = sub.add_parser("summarize")
    report_p.add_argument("--score-dir", type=Path, required=True)
    for p in (evaluate_p, report_p):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "score" and args.all_ground_samples:
        scan_dir, output_dir = args.scan, args.output
        output_dir.mkdir(parents=True, exist_ok=True)
        args.ground_only = True
        for j in range(16):
            args.sample = j
            args.scan = scan_dir / f"scan_{j:02d}.npz"
            args.output = output_dir / f"score_{j:02d}.json"
            evaluate(args)
    elif args.mode == "score":
        evaluate(args)
    else:
        summarize(args)
