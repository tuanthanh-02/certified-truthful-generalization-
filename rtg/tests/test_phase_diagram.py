"""The phase diagram's two exact zeros, pinned as claims rather than as pixels.

`experiments/plot_phase.py` draws a figure, and a figure cannot be regression-tested usefully.  What the
paper actually asserts from it are three numbers -- the grid, the two boundaries that are exactly zero,
and the count of cells with a positive gap -- so those are pinned here against the artifact, and the
grid-building function is pinned against a hand-made input.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

E1 = ROOT / "runs" / "rtg" / "e1"
EPS = 1e-9


def test_grid_averages_over_the_structures_at_each_point():
    from plot_phase import grid
    rows = [{"skew": s, "rho_mult": m, "saved_rel": v}
            for s, m, v in [(0.0, 0.1, 0.0), (0.0, 0.1, 0.0), (0.0, 0.5, 0.0), (0.0, 0.5, 0.0),
                            (1.0, 0.1, 0.20), (1.0, 0.1, 0.40), (1.0, 0.5, 0.05), (1.0, 0.5, 0.05)]]
    g = grid(rows, [0.0, 1.0], [0.1, 0.5])
    assert g[0] == [0.0, 0.0]
    assert g[1] == [pytest.approx(30.0), pytest.approx(5.0)]     # percent, mean of the two structures


@pytest.mark.skipif(not (E1 / "where_rtg_wins.json").exists(), reason="sweep not run")
def test_the_two_boundaries_are_exactly_zero_not_merely_small():
    """A uniform prior and a loose bound each give zero saving in every cell.

    These are the sentences the figure's caption leads on, so "exactly" has to mean exactly: a tolerance
    of 1e-9 against values that are literally 0.0, not a rounding to two decimals.
    """
    rows = json.loads((E1 / "where_rtg_wins.json").read_text(encoding="utf-8"))
    flat = [r for r in rows if r["skew"] == min(r2["skew"] for r2 in rows)]
    loose = [r for r in rows if r["rho_mult"] == max(r2["rho_mult"] for r2 in rows)]
    assert flat and loose
    assert max(abs(r["saved"]) for r in flat) == 0.0
    assert max(abs(r["saved"]) for r in loose) == 0.0


@pytest.mark.skipif(not (E1 / "phase_diagram.json").exists(), reason="plot_phase not run")
def test_the_artifact_agrees_with_the_sweep_it_was_built_from():
    """The derived counts must come from the sweep, not from a number typed into the text."""
    rows = json.loads((E1 / "where_rtg_wins.json").read_text(encoding="utf-8"))
    ph = json.loads((E1 / "phase_diagram.json").read_text(encoding="utf-8"))
    assert ph["cells"] == len(rows)
    assert ph["positive"] == sum(r["saved"] > EPS for r in rows)
    assert ph["peak_mean"] == pytest.approx(max(max(r) for r in ph["grid"]))
    # the corner the paper claims: the peak of the grid is at the tightest rho and the largest skew
    top = max((v, i, j) for i, row in enumerate(ph["grid"]) for j, v in enumerate(row))
    assert (top[1], top[2]) == (len(ph["skews"]) - 1, 0)
