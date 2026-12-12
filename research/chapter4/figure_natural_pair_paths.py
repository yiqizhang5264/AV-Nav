"""Plot two bound natural policy trajectories using returned actions and pre-action Habitat GPS."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


STEP = re.compile(r"^Step: (\d+) \| Mode: ([^|]+?) \| Action: (\d+)\s*$", re.MULTILINE)
STYLES = {
    "control": ("Native control", "#a75c18", "--"),
    "candidate": ("Surface-memory turn", "#006e86", "-"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_arm(pair, name):
    record_path = Path(pair[name])
    record = json.loads(record_path.read_text())
    if digest(record_path) != pair[name + "_sha"] or record["status"] != "complete" or record["uid"] != pair["uid"]:
        raise ValueError("Terminal record does not match the bound pair")
    base = record_path.parent
    prefix_file = base / "prefix.jsonl"
    trace_file = base / "ch4_surface_memory.jsonl"
    log_file = base / "worker.log"
    outcome_file = base / "outcome.json"
    files = [record_path, prefix_file, trace_file, log_file, outcome_file]
    hashes = {str(p): digest(p) for p in files}
    if hashes[str(prefix_file)] != record["prefix_sha"] or hashes[str(trace_file)] != record["trace_sha"]:
        raise ValueError("A registered input trace has changed")
    prefix = [json.loads(q) for q in prefix_file.read_text().splitlines()]
    outcome = json.loads(outcome_file.read_text())
    actions = [q["action"] for q in prefix]
    if not prefix or outcome["truncated_protocol"] or actions != outcome["actions"] or len(prefix) != record["action_count"]:
        raise ValueError("Incomplete natural endpoint")
    steps = STEP.findall(log_file.read_text(errors="replace"))
    t = np.arange(len(prefix))
    if [q["t"] for q in prefix] != t.tolist() or [int(i) for i, _, _ in steps] != t.tolist():
        raise ValueError("Missing or duplicated native mode at an action index")
    modes = [m.strip() for _, m, _ in steps]
    gps = np.asarray([q["gps"] for q in prefix], dtype=float)
    if gps.shape != (len(prefix), 3) or not np.isfinite(gps).all():
        raise ValueError("Three-dimensional GPS is required at each action")
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(gps, axis=0), axis=1))]
    measured = dict(arm=record["arm"], uid=record["uid"], row_sha256=record["row_sha256"], seed=record["seed"],
                    steps=len(prefix), success=record["success"], spl=record["spl"],
                    last_action=actions[-1], last_observed_gps=gps[-1].tolist(),
                    stop_pose_observed=actions[-1] == 0, cumulative_observed_3d_m=float(cumulative[-1]),
                    recorded_path_length_m=record["path_length_m"], mode_counts=dict(Counter(modes)),
                    first_native_navigate=next((i for i, m in enumerate(modes) if m == "navigate"), None),
                    input_sha256=hashes)
    return measured, gps, cumulative, actions


def run(comparison, out):
    pair = json.loads(comparison.read_text())
    if pair["status"] != "bound" or not pair["prefix"]["predecision_inputs_equal"]:
        raise ValueError("An input-matched, bound natural pair is required")
    arms = {name: read_arm(pair, name) for name in STYLES}
    control, active = arms.values()
    if (control[0]["row_sha256"], control[0]["seed"]) != (active[0]["row_sha256"], active[0]["seed"]):
        raise ValueError("Paired source or seed changed")
    first = next((i for i, (a, b) in enumerate(zip(control[3], active[3])) if a != b), None)
    if first != pair["prefix"]["first_changed_action"]:
        raise ValueError("Returned actions disagree with recorded first divergence")
    shared = min(len(control[3]), len(active[3])) if first is None else first + 1
    if not np.allclose(control[1][:shared], active[1][:shared], rtol=0., atol=1e-5):
        raise ValueError("Different positions before the first changed action")

    fig, (plane, length) = plt.subplots(1, 2, figsize=(10.5, 5.15), gridspec_kw={"width_ratios": [1, 1.1]})
    for ax in (plane, length):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18, linewidth=.6)
        ax.set_axisbelow(True)
    trajectory_handles = []
    has_nav = False
    for name, (data, gps, cumulative, _) in arms.items():
        label, color, linestyle = STYLES[name]
        xy = -gps[:, [2, 0]]
        ix = np.arange(len(gps))
        plane.plot(*xy.T, ls=linestyle, lw=2., color=color, alpha=.9)
        line, = length.plot(ix, cumulative, ls=linestyle, lw=2., color=color, label=label)
        trajectory_handles.append(line)
        nav = data["first_native_navigate"]
        # Different radii keep coincident arrival markers visible without moving coordinates.
        radius = 12 if name == "control" else 8
        for ax, xs, ys in ((plane, *xy.T), (length, ix, cumulative)):
            if nav is not None:
                has_nav = True
                ax.plot(xs[nav], ys[nav], marker="^", ms=radius - 2, mfc="none", mec=color, mew=1.6, zorder=5)
            ax.plot(xs[-1], ys[-1], marker="o", ms=radius, mfc="none", mec=color, mew=1.8, zorder=6)
    gps, cumulative = control[1:3]
    xy = -gps[:, [2, 0]]
    for ax, xs, ys in ((plane, *xy.T), (length, np.arange(len(gps)), cumulative)):
        ax.plot(xs[0], ys[0], marker="*", ms=10, mfc="black", mec="white", mew=.5, zorder=8)
        if first is not None:
            ax.plot(xs[first], ys[first], marker="D", ms=9, mfc="none", mec="#623390", mew=1.6, zorder=7)
    plane.set(xlabel="Horizontal x = −GPS[2] (m)", ylabel="Horizontal y = −GPS[0] (m)", aspect="equal")
    length.set(xlabel="Executed actions before GPS sample", ylabel="Cumulative 3-D GPS distance (m)")
    plane.set_title("Horizontal trajectory", loc="left", fontweight="bold")
    length.set_title("Distance travelled", loc="left", fontweight="bold")
    handles = list(trajectory_handles)
    markers = [("*", "Start", "black")]
    if first is not None:
        markers.append(("D", f"First changed action (t={first})", "#623390"))
    if has_nav:
        markers.append(("^", "First native navigate", "#444444"))
    endpoint = "STOP pose" if all(a[0]["stop_pose_observed"] for a in arms.values()) else "Last recorded pose"
    markers.append(("o", endpoint, "#444444"))
    for marker, label, color in markers:
        handles.append(Line2D([], [], ls="none", marker=marker, ms=7, mec=color,
                              mfc=color if marker == "*" else "none", label=label))
    fig.suptitle(pair["uid"], y=.98, weight="bold", fontsize=13)
    fig.subplots_adjust(top=.84, bottom=.24, left=.08, right=.98, wspace=.28)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .015), ncol=3, frameon=False, fontsize=9)
    out.mkdir(parents=True, exist_ok=False)
    fig.savefig(out / "natural_pair_paths.png", dpi=175, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)
    metadata = dict(uid=pair["uid"], comparison=str(comparison), comparison_sha256=digest(comparison),
                    script_sha256=digest(Path(__file__)), first_changed_action=first,
                    coordinate_axes=["-gps[2]", "-gps[0]"], roles={k: v[0] for k, v in arms.items()},
                    scope="Pre-action GPS in metres; cumulative 3-D Euclidean distance. Logged navigation mode "
                          "is not an oracle target identity. A terminal forward action can have an unobserved final displacement.")
    (out / "natural_pair_paths.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.comparison, args.out)
