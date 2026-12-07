"""The sparse reformulation: two nonzeros per posterior row, and the *same* optimum.

§4 claims the LP scales because of how it is written, not because of the solver: one mass variable per
node turns a |pairs| x |pairs| inequality matrix into one with two nonzeros per row.  That claim is only
worth making if the reformulation is exact, so the first test here is that the two formulations agree --
on the largest cell the paper reports, only the sparse path is ever run, and nothing else would catch it
if the two drifted apart.
"""
import numpy as np
import pytest
import scipy.sparse as sp

from rtg.lattice import Lattice
from rtg.rtg import build_lp, build_lp_sparse, solve_rtg


def tiny():
    parent = {"a": "g1", "b": "g1", "c": "g2", "d": "g2", "g1": "top", "g2": "top", "top": None}
    valid = set()
    for v in ("a", "b", "c", "d"):
        n = v
        while n is not None:
            valid.add((n, v))
            n = parent[n]
    return (Lattice(values=["a", "b", "c", "d"], nodes=list(parent), parent=parent, valid=valid),
            {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1})


@pytest.mark.parametrize("rho", [0.45, 0.6, 0.8, 1.0])
def test_the_two_formulations_give_the_same_optimum(rho):
    """The reformulation must be exact: the big cells only ever run the sparse path."""
    lat, pr = tiny()
    dense = solve_rtg(lat, pr, rho, sparse=False)
    sparse = solve_rtg(lat, pr, rho, sparse=True)
    assert dense.status == sparse.status == "ok"
    assert dense.expected_cost() == pytest.approx(sparse.expected_cost(), abs=1e-9)
    assert dense.check_constraints(rho)["ok"] and sparse.check_constraints(rho)["ok"]


def test_the_posterior_rows_carry_exactly_two_nonzeros():
    """This is the sentence §4 makes, so it is pinned rather than measured once and quoted."""
    lat, pr = tiny()
    lp = build_lp_sparse(lat, pr, 0.6)
    A = lp.A_ub if sp.issparse(lp.A_ub) else sp.csr_matrix(lp.A_ub)
    per_row = np.diff(A.tocsr().indptr)
    assert set(per_row.tolist()) == {2}, per_row.tolist()
    assert lp.n_mass == len(lat.nodes)          # one mass variable per node, and no more


def test_the_direct_formulation_is_quadratic_in_the_pairs():
    """|pairs| x |pairs| is the thing the reformulation removes, so the shape is pinned too."""
    lat, pr = tiny()
    lp = build_lp(lat, pr, 0.6)
    assert lp.A_ub.shape == (len(lp.pairs), len(lp.pairs))
    assert lp.n_mass == 0
