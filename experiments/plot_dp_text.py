"""The DP-text result as a figure: replacement has no operating point that is both private and truthful.

The claim is a *shape*, and the paper told it in prose.  Left: of the spans the sanitizer actually
changes, the share whose sentence is still entailed by the original -- flat and low at every epsilon,
for every candidate-set size, on both splits.  Right: the share of spans it returns unchanged -- the
only way its headline entailment rises.  Two panels, not two y-axes: they are different measures.

A point is drawn only where at least MIN_CHANGED spans changed; at the largest epsilon a handful do, and
a rate over six spans is not a measurement.

    python experiments/plot_dp_text.py

Output: runs/rtg/e1/fig_dp_text.{png,pdf}
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "runs" / "rtg" / "e1"

# the project's categorical slots, validated with the dataviz palette checker (light surface)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#fcfcfb"
MIN_CHANGED = 30

SERIES = [  # (artifact, label, colour, dash) -- fixed order, colour follows the entity
    ("dp_text.r1-build", "whole family", BLUE, "-"),
    ("dp_text.r1-build.top20", "20 nearest", ORANGE, "-"),
    ("dp_text.r1-build.top5", "5 nearest", AQUA, "-"),
    ("dp_text.r1-pool", "whole family, held out", BLUE, (0, (4, 2))),
]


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
    loaded = []
    for name, label, colour, dash in SERIES:
        p = E1 / f"{name}.json"
        if not p.exists():
            print(f"[plot_dp_text] missing {p}; skipping that series")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        pts = []
        for e, v in sorted(d["by_eps"].items(), key=lambda kv: float(kv[0])):
            changed = v.get("changed", v["spans"] - v["identity"])
            pts.append((float(e), v["entail_rate_when_changed"] if changed >= MIN_CHANGED else None,
                        v["identity_rate"]))
        loaded.append((label, colour, dash, pts))
    if not loaded:
        sys.exit("[plot_dp_text] no dp_text artifacts found")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), facecolor=SURFACE)
    for label, colour, dash, pts in loaded:
        xs = [e for e, t, _ in pts if t is not None]
        ax1.plot(xs, [100 * t for _e, t, _ in pts if t is not None], color=colour, lw=2,
                 ls=dash, marker="o", ms=4.5, mec=SURFACE, mew=1, label=label)
        ax2.plot([e for e, _t, _i in pts], [100 * i for _e, _t, i in pts], color=colour, lw=2,
                 ls=dash, marker="o", ms=4.5, mec=SURFACE, mew=1, label=label)
    for ax in (ax1, ax2):
        style(ax)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.set_xlabel("ε  (less private →)", color=INK2, fontsize=8)
    ax1.set_ylim(0, 25)
    ax1.set_yticks([0, 5, 10, 15, 20, 25], ["0%", "5%", "10%", "15%", "20%", "25%"])
    ax1.set_title("of the spans it changes, how many stay true", color=INK, fontsize=9, loc="left")
    ax2.set_ylim(0, 104)
    ax2.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax2.set_title("spans it returns unchanged", color=INK, fontsize=9, loc="left")
    # direct labels on the left panel, in ink (identity is the mark beside the label, not its colour)
    # The two whole-family lines nearly coincide, so they share one label; a label each collided with
    # the line between them on the first render.
    first = {label: next(((e, t) for e, t, _ in pts if t is not None), None)
             for label, _c, _d, pts in loaded}
    notes = [("5 nearest", "5 nearest", 1.7), ("20 nearest", "20 nearest", 2.4),
             ("whole family", "whole family (dashed: held out)", -2.6)]
    for key, text, dy in notes:
        if first.get(key):
            e, t = first[key]
            ax1.annotate(text, (e, 100 * t), xytext=(e * 1.05, 100 * t + dy), fontsize=7.5,
                         color=INK2, va="center")
    leg = ax2.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left", handlelength=2.6)
    leg.set_title(None)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(E1 / f"fig_dp_text.{ext}", dpi=200, facecolor=SURFACE, bbox_inches="tight",
                    metadata=meta)
    plt.close(fig)
    print(f"[plot_dp_text] → {E1 / 'fig_dp_text.png'}")


if __name__ == "__main__":
    main()
