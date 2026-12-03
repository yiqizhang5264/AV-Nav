"""Plot failure opportunity classes and the empirical STOP rank CDF from a completed audit."""
import argparse
import hashlib
import io
import json
import math
from itertools import accumulate
from pathlib import Path

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter


INK = "#263137"
MUTED = "#536169"
ACCENT = "#08786E"


def counts(summary):
    failure, success = (summary["by_original_success"][k] for k in ("0", "1"))
    if summary["selected"] != failure["episodes"] + success["episodes"]:
        raise ValueError("Selected total disagrees with original outcome counts")
    if any(g["episodes"] != g["aligned"] + g["unknown"] for g in (failure, success)):
        raise ValueError("Original denominators disagree with replay coverage")
    prior_out = failure["visited_then_final_pre_outside"]
    rows = [
        ("Never eligible before an action", failure["never_pre_inside"], "#899398"),
        ("Eligible earlier, outside at final decision", prior_out, MUTED),
        ("Eligible at final decision", failure["ever_pre_inside"] - prior_out, ACCENT),
    ]
    if failure["unknown"]:
        rows.append(("Replay unknown", failure["unknown"], "#C6CED1"))
    if (any(type(n) is not int or n < 0 for _, n, _ in rows)
            or sum(n for _, n, _ in rows) != failure["episodes"] or failure["episodes"] < 1):
        raise ValueError("Failure classes do not partition the original group")
    raw = success["stop_opportunity_ordinal_histogram"]
    stops = sorted((int(k), n) for k, n in raw.items())
    if (not stops or len(stops) != len({k for k, _ in stops})
            or any(k < 1 or type(n) is not int or n < 1 for k, n in stops)
            or sum(n for _, n in stops) != success["aligned"]):
        raise ValueError("STOP ranks must partition all aligned original successes")
    return failure, success, rows, stops


def heading(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=28)
    ax.text(0, 1.045, subtitle, transform=ax.transAxes, ha="left", va="baseline", fontsize=9.5, color=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#ADB6BA")
    ax.tick_params(length=3, color="#879297", labelcolor=INK)


def draw(summary):
    failure, success, rows, stops = counts(summary)
    radius = summary["radius_m"]
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid protocol distance")
    fig = Figure(figsize=(10.5, 4.55), facecolor="white")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(ncols=2, gridspec_kw=dict(width_ratios=(1.04, 1)))
    fig.subplots_adjust(left=.045, right=.97, bottom=.235, top=.795, wspace=.265)
    heading(left, "A   Where failed episodes ended", f"All original failures  (n = {failure['episodes']:,})")
    for i, (label, n, color) in enumerate(rows):
        y = len(rows) - i - 1
        pct = 100 * n / failure["episodes"]
        left.barh(y, pct, height=.22, color=color, zorder=2)
        left.text(0, y+.20, label, fontsize=9.1, color=INK, ha="left", va="bottom")
        left.text(100, y+.20, f"{n:,}  ({pct:.1f}%)", fontsize=9.1, color=INK, ha="right", va="bottom")
    left.set(xlim=(0, 100), ylim=(-.32, len(rows)-.36), yticks=[], xlabel="Share of original failures")
    left.spines["left"].set_visible(False)
    left.xaxis.set_major_locator(FixedLocator([0,25,50,75,100]))
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))

    sub = f"Aligned original successes  (n = {success['aligned']:,})"
    if success["unknown"]:
        sub += f"     Unknown = {success['unknown']:,}"
    heading(right, "B   When successful episodes stopped", sub)
    ranks, frequencies = zip(*stops)
    cdf = [100*n/success["aligned"] for n in accumulate(frequencies)]
    use_log = ranks[-1] >= 25
    if use_log:
        right.set_xscale("log")
        end = ranks[-1] * 1.08
        start = .83
        ticks = [m * 10**e for e in range(1 + int(math.log10(ranks[-1]))) for m in (1,2,5)
                 if m * 10**e <= ranks[-1]]
        right.minorticks_off()
    else:
        start, end = .8, ranks[-1] + .35
        ticks = [1] if ranks[-1]==1 else sorted({1, ranks[-1], *range(2, ranks[-1], max(1,ranks[-1]//5))})
    right.step([start,*ranks,end], [0,*cdf,100], where="post", color=ACCENT, linewidth=2.1, zorder=3)
    right.set(xlim=(start,end), ylim=(0,102), ylabel="Cumulative share stopped",
              xlabel="Eligible decision number across all visits" + (" (log scale)" if use_log else ""))
    right.xaxis.set_major_locator(FixedLocator(ticks))
    right.xaxis.set_major_formatter(FuncFormatter(lambda v, _: str(round(v))))
    right.yaxis.set_major_locator(FixedLocator([0,25,50,75,100]))
    right.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    right.grid(axis="y", color="#DCE1E3", linewidth=.65)
    fig.text(.045, .051, f"An eligible decision starts at geodesic distance < {radius:.2f} m from a valid goal viewpoint. "
             "The state after the final action adds no decision.", fontsize=9, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".png":
        parser.error("Output must be a fresh PNG path")
    source = args.summary.read_bytes()
    fingerprint = hashlib.sha256(source).hexdigest()
    with rc_context({"font.family":"DejaVu Sans", "axes.labelcolor":INK, "axes.labelsize":9.5,
                     "xtick.labelsize":9, "ytick.labelsize":9}):
        figure = draw(json.loads(source))
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=240, metadata={
            "Title":"ObjectNav stopping opportunities",
            "Description":"Original HM3Dv1 outcomes and replayed pre-action legal-viewpoint distances.",
            "SourceSummary":args.summary.name, "SourceSummarySHA256":fingerprint,
        })
    with args.out.open("xb") as stream:
        stream.write(buffer.getbuffer())
    print(f"{args.out}  summary SHA-256 {fingerprint}")


if __name__ == "__main__":
    main()
