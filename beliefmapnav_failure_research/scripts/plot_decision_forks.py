"""Plot paired next-frame visibility and separate terminal STOP comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


STUDY = Path(__file__).resolve().parents[1]
ACTIONS = {0: "Stop", 1: "Forward", 2: "Turn left", 3: "Turn right"}
INK = "#203246"
MUTED = "#526476"
GRAY = "#BBC5CF"
BLUE = "#305C88"
TEAL = "#177969"
RUST = "#AC5534"


def load_inputs(data_dir):
    views = json.loads((data_dir / "next_view.json").read_text(encoding="utf-8"))
    stop = json.loads((data_dir / "stop_summary.json").read_text(encoding="utf-8"))
    if len(views) != 2 or len({row["uid"] for row in views}) != 2:
        raise ValueError("This figure expects two distinct paired trajectory forks")
    return views, stop


def visibility_rows(row):
    original, admitted = (row["branches"][name] for name in ("factual", "admitted"))
    for branch in (original, admitted):
        if [frame["t"] for frame in branch["frames"]] != [row["t"], row["t"] + 1]:
            raise ValueError(f"Nonconsecutive frames for {row['uid']}")
    if original["frames"][0] != admitted["frames"][0]:
        raise ValueError(f"Mismatched initial observations for {row['uid']}")
    frames = [original["frames"][0], original["frames"][1], admitted["frames"][1]]
    labels = ["Start", f"Original\n{ACTIONS[original['action']]}", f"Admit once\n{ACTIONS[admitted['action']]}"]
    ratios = []
    for frame in frames:
        count, total = frame["legal_pixels"], frame["total_pixels"]
        if not 0 <= count <= total or not total:
            raise ValueError(f"Invalid legal-target pixel fraction for {row['uid']}")
        ratios.append(100 * count / total)
    return labels, ratios


def draw(views, stop, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
                         "axes.unicode_minus": False})
    fig = plt.figure(figsize=(13, 5.5))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.55], left=.065, right=.98,
                            top=.74, bottom=.22, wspace=.27)
    first = fig.add_subplot(grid[0, 0])
    second = fig.add_subplot(grid[0, 1], sharey=first)
    right = fig.add_subplot(grid[0, 2])
    for ax in (first, second, right):
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#82909D")
        ax.tick_params(axis="both", length=0, pad=6)
        ax.grid(axis="y", color="#DFE5EB", linewidth=.8)
        ax.set_axisbelow(True)
    first.set_ylabel("Legal target pixels / full image (%)")
    second.tick_params(axis="y", labelleft=False)
    first.set_ylim(bottom=0)
    plotted_views = [visibility_rows(row) for row in views]
    first.set_ylim(0, 1.18 * max(max(percentages) for _, percentages in plotted_views))
    first.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    left_start = first.get_position().x0
    right_start = right.get_position().x0
    fig.text(left_start, .94, "A   Target visibility after one action", fontsize=16, weight="bold")
    fig.text(right_start, .94, "B   Episode outcomes under STOP", fontsize=16, weight="bold")

    for ax, row, (labels, percentages) in zip((first, second), views, plotted_views):
        scene, ep = row["uid"].rsplit(":", 1)
        ax.set_title(f"{scene}  ·  episode {ep}  ·  t = {row['t']}", fontsize=10,
                     loc="left", pad=10, color=MUTED)
        bars = ax.bar(range(3), percentages, width=.65, color=[GRAY, BLUE, TEAL], zorder=3)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in percentages], padding=4,
                     fontsize=10, color=INK)
        ax.set_xticks(range(3), labels, fontsize=9)
    trigger_n = stop["episodes_with_trigger"]
    fig.text(right_start, .82, f"{trigger_n:,} triggering episodes across {stop['population']:,} evaluated",
             fontsize=10, color=MUTED)
    labels, recovered, lost = [], [], []
    for key, label in (("unconditional_stop", "Always STOP"),
                       ("privileged_stop_if_legal", "STOP if legal\n(oracle)")):
        arm = stop[key]
        transitions = arm["transitions_within_trigger_group"]
        if sum(transitions.values()) != trigger_n:
            raise ValueError("STOP transition counts disagree with the trigger cohort")
        labels.append(label)
        recovered.append(transitions.get("0_to_1", 0))
        lost.append(transitions.get("1_to_0", 0))
    width = .32
    for offset, values, name, color in ((-.5, recovered, "Failure → success", TEAL),
                                        (.5, lost, "Success → failure", RUST)):
        bars = right.bar([x + offset * width for x in range(2)], values,
                         width=width, label=name, color=color, zorder=3)
        right.bar_label(bars, padding=4, fontsize=11, color=INK)
    right.set_xticks(range(2), labels)
    right.set_xlim(-.55, 1.55)
    right.set_ylim(0, 1.22 * max(recovered + lost + [1]))
    right.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    right.set_ylabel("Episodes")
    right.legend(loc="upper right", ncols=1, borderaxespad=0, handlelength=1.1,
                 fontsize=9, frameon=False)
    fig.text(left_start, .055, "Both actions start from the same observation within each episode.",
             fontsize=10, color=MUTED)
    fig.text(right_start, .055, "STOP is tested at the first counter-21 invalidation.",
             fontsize=10, color=MUTED)
    fig.savefig(out, dpi=165, facecolor="white", metadata={"Software": "Matplotlib"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=STUDY / "aggregates" / "decision_forks_01")
    parser.add_argument("--out", type=Path, default=STUDY / "figures" / "decision_forks_01.png")
    args = parser.parse_args()
    draw(*load_inputs(args.data_dir), args.out)


if __name__ == "__main__":
    main()
