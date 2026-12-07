"""Figure: information released as the vulnerability cap loosens, one panel per benchmark.

Reads runs/rtg/e1/frontier_v.json (experiments/frontier_v.py) and writes fig_frontier.{png,pdf}.  The
point of the figure is the left edge: at the floor, t = 0, both deterministic Det-OPT and the exponential
mechanism release nothing and RTG does not, which is Theorem 1 and Corollary 1 seen as a curve rather
than a count of cells.  The palette is the project's (plot_dp_text.py), so the figures read as a set.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "runs" / "rtg" / "e1"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#fcfcfb"
SERIES = [("rtg", "RTG", BLUE, "-", "o"), ("det", "Det-OPT", ORANGE, "-", "s"),
          ("em", "exponential mechanism", AQUA, (0, (4, 2)), "^")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    p = E1 / "frontier_v.json"
    if not p.exists():
        sys.exit(f"[plot_frontier] missing {p}; run experiments/frontier_v.py first")
    summ = json.loads(p.read_text(encoding="utf-8"))["summary"]
    order = [b for b in ("TAB", "Adult", "DB-Bio") if b in summ]
    fig, axes = plt.subplots(1, len(order), figsize=(7.2, 1.64), facecolor=SURFACE, sharey=True)
    axes = [axes] if len(order) == 1 else list(axes)
    for ax, b in zip(axes, order):
        ts = sorted(float(t) for t in summ[b])
        for key, label, colour, dash, mk in SERIES:
            ys = [100 * summ[b][str(t) if str(t) in summ[b] else repr(t)][key] for t in ts]
            ax.plot(ts, ys, color=colour, lw=2, ls=dash, marker=mk, ms=4, mec=SURFACE, mew=0.8,
                    label=label)
        style(ax)
        n = summ[b][str(ts[0])]["families"]
        ax.set_title(f"{b}  ({n} families)", color=INK, fontsize=9, loc="left")
        # A square-root axis: half the grid sits below t = 0.05, and that is where the result is.  On a
        # linear axis the floor and the next three points were one smudge at the left edge.
        ax.set_xscale("function", functions=(lambda x: x ** 0.5, lambda x: x ** 2))
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.01, 0.05, 0.2, 0.5, 1], ["0", ".01", ".05", ".2", ".5", "1"])
        ax.minorticks_off()
        ax.set_xlabel("vulnerability cap t  (0 = the floor)", color=INK2, fontsize=8)
        # The left edge is the result.  Its value goes in the empty lower right, where no curve runs:
        # beside the point it sat on top of the RTG and Det-OPT lines on the first two renders.
        y0 = 100 * summ[b][str(ts[0])]["rtg"]
        ax.text(0.97, 0.05, f"at the floor: RTG {y0:.0f}%,\nthe others 0%", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7.5, color=INK2)
    axes[0].set_ylim(0, 104)
    axes[0].set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axes[0].set_ylabel("information released\n(share of the prior's entropy)", color=INK2, fontsize=8)
    # one legend for the row, above it, so it covers no data in any panel
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper center", ncol=3,
               handlelength=2.4, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(E1 / f"fig_frontier.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight",
                    metadata=meta)
    plt.close(fig)
    print(f"[plot_frontier] → {E1 / 'fig_frontier.png'}")


if __name__ == "__main__":
    main()
