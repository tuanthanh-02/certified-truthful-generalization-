"""The floor-informativeness threshold rho* = 1/n*, pinned on lattices checkable by hand.

`experiments/floor_informative.py` shows the threshold predicts all 77 cells of the real grid.  That is
evidence, not a proof, and the theorem it states was written by me rather than derived from the solver, so
the sharp cases are pinned here: the threshold must be *exactly* 1/n*, not approximately.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from rtg.compare import gains
from rtg.lattice import Lattice
from rtg.rtg import solve_rtg


def lattice_from(parent, values):
    valid = set()
    for v in values:
        n = v
        while n is not None:
            valid.add((n, v))
            n = parent[n]
    return Lattice(values=list(values), nodes=list(parent), parent=parent, valid=valid)


def narrow():
    """The mode `a` sits under a two-value group, so n* = 2 and rho* = 1/2."""
    parent = {"a": "g1", "b": "g1", "c": "g2", "d": "g2", "g1": "top", "g2": "top", "top": None}
    return lattice_from(parent, ("a", "b", "c", "d")), {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}


def wide():
    """The same prior with the mode under a three-value group, so n* = 3 and rho* = 1/3."""
    parent = {"a": "g1", "b": "g1", "c": "g1", "d": "g2", "g1": "top", "g2": "top", "top": None}
    return lattice_from(parent, ("a", "b", "c", "d")), {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}


def mi_at_floor(lat, pr, rho):
    floor = max(pr.values())
    m = solve_rtg(lat, pr, rho, vuln_cap=floor)
    if m.status != "ok":
        return None
    g = gains(m, lat, pr)
    assert g["bayes_vulnerability"] <= floor + 1e-7        # the cap really is honoured
    return g["mutual_information"]


def test_threshold_formula_matches_the_lattice():
    from floor_informative import threshold
    t = threshold(*narrow())
    assert (t["n_star"], t["node"], t["rho_star"], t["rho_min"]) == (2, "g1", 0.5, 0.4)
    t = threshold(*wide())
    assert (t["n_star"], t["node"], t["rho_star"]) == (3, "g1", pytest.approx(1 / 3))


@pytest.mark.parametrize("rho", [0.40, 0.45, 0.49, 0.4999])
def test_silent_strictly_below_the_threshold(rho):
    lat, pr = narrow()
    assert mi_at_floor(lat, pr, rho) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("rho", [0.50, 0.55, 0.70])
def test_informative_at_and_above_the_threshold(rho):
    lat, pr = narrow()
    assert mi_at_floor(lat, pr, rho) > 1e-6


def test_the_threshold_is_sharp_not_approximate():
    """MI jumps at exactly 1/n*, so the theorem is an iff and not a rule of thumb."""
    lat, pr = narrow()
    below = mi_at_floor(lat, pr, 0.5 - 1e-6)
    at = mi_at_floor(lat, pr, 0.5)
    assert below == pytest.approx(0.0, abs=1e-9)
    assert at > 1e-3


def test_a_wider_group_above_the_mode_lowers_the_threshold():
    """n* is the width of the group the mode hides in, so widening it buys a tighter rho.

    This is the design reading the paper takes from the theorem: where the floor becomes informative is
    a property of the lattice above the prior mode, and the prior is unchanged between the two cases.
    """
    narrow_lat, pr = narrow()
    wide_lat, pr2 = wide()
    assert pr == pr2
    assert mi_at_floor(narrow_lat, pr, 0.45) == pytest.approx(0.0, abs=1e-9)
    assert mi_at_floor(wide_lat, pr, 0.45) > 1e-6          # same prior, same rho, wider group
