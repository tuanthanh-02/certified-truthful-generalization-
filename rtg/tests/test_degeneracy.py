"""The derived degeneracy test must agree with the hand-written list it replaces.

``DEGENERATE_FAMILIES`` was curated by reading R1's lattices.  ``degenerate_reason`` derives the same
judgement from structure so that a new benchmark needs no curation -- but a derivation that disagreed
with the curated list would mean one of the two is wrong, and this pins which.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from rtg.compare import DEGENERATE_FAMILIES, degenerate_reason, reportable_lattices
from rtg.lattice import Lattice


def build(parent, values):
    valid = set()
    for v in values:
        n = v
        while n is not None:
            valid.add((n, v))
            n = parent[n]
    return Lattice(values=list(values), nodes=list(parent), parent=parent, valid=valid)


def test_a_star_lattice_is_degenerate():
    """Values straight under the root: every release either identifies the value or is ⊤."""
    lat = build({"a": "top", "b": "top", "c": "top", "top": None}, ("a", "b", "c"))
    assert degenerate_reason(lat) is not None


def test_a_node_covering_every_value_does_not_rescue_it():
    """One intermediate node whose pre-image is all of V is a relabelling of ⊤ — R1/ETHNIC's shape."""
    lat = build({"a": "g", "b": "g", "c": "g", "g": "top", "top": None}, ("a", "b", "c"))
    assert degenerate_reason(lat) is not None


def test_a_proper_group_makes_it_usable():
    lat = build({"a": "g", "b": "g", "c": "top", "g": "top", "top": None}, ("a", "b", "c"))
    assert degenerate_reason(lat) is None


@pytest.mark.skipif(not (ROOT / "experiments" / "lattices" / "r1_ethnic.json").exists(),
                    reason="R1 lattices not present")
def test_it_reproduces_the_curated_list_on_r1():
    from a3plus import lattices_of
    lats, _ = lattices_of("r1-build")
    keep, dropped = reportable_lattices(lats)
    assert set(dropped) == DEGENERATE_FAMILIES, (set(dropped), DEGENERATE_FAMILIES)
    assert set(keep) == set(lats) - DEGENERATE_FAMILIES


@pytest.mark.skipif(not (ROOT / "experiments" / "lattices" / "r2_sex.json").exists(),
                    reason="R2 lattices not present")
def test_r2_sex_is_caught_without_being_named():
    """The point of deriving it: R2 needed no entry in the list."""
    from a3plus import lattices_of
    lats, _ = lattices_of("r2-build")
    keep, dropped = reportable_lattices(lats)
    assert "SEX" in dropped and "SEX" not in keep
    assert "OCCUPATION" in keep          # and R2's OCCUPATION is not confused with R1's
