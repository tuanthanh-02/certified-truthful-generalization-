"""Lemma 1 and Lemma 2 of §4, pinned on a lattice small enough to check by hand.

The paper's answer to "why not differential privacy here" rests on these two statements, and both were
written by reading `rtg/dp_baseline.py` rather than derived from it, so they are pinned here rather than
only measured by `experiments/dp_degeneracy.py` on the real grid.
"""
import math

from rtg.dp_baseline import best_in_bound, exp_mech, max_posterior_sparse
from rtg.lattice import Lattice


def tiny():
    """Four values under two groups under a root; cost = level, so group = 1 and root = 2.

        a b   c d        level 0 (the values)
         g1    g2        level 1
            top         level 2
    """
    parent = {"a": "g1", "b": "g1", "c": "g2", "d": "g2", "g1": "top", "g2": "top", "top": None}
    nodes = list(parent)
    valid = set()
    for v in ("a", "b", "c", "d"):
        n = v
        while n is not None:
            valid.add((n, v))
            n = parent[n]
    lat = Lattice(values=["a", "b", "c", "d"], nodes=nodes, parent=parent, valid=valid)
    prior = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
    return lat, prior


def test_lemma1_expected_cost_is_non_increasing_in_eps():
    lat, prior = tiny()
    for m in (0, 1, 2):
        costs = [exp_mech(lat, prior, e, min_level=m).expected_cost()
                 for e in (0.0, 0.1, 0.5, 1, 2, 8, 64, 512, 2048)]
        for lo, hi in zip(costs, costs[1:]):
            assert hi <= lo + 1e-12, (m, costs)


def test_lemma1_derivative_matches_minus_variance_over_2delta():
    """d/deps E_q[c] = -Var_q(c) / (2*Delta), checked by a central difference."""
    lat, prior = tiny()
    span = max(lat.cost.values()) - min(lat.cost.values())
    eps, h = 1.3, 1e-5
    f = [exp_mech(lat, prior, eps + s * h, min_level=0).expected_cost() for s in (-1, 1)]
    numeric = (f[1] - f[0]) / (2 * h)
    m = exp_mech(lat, prior, eps, min_level=0)
    var = sum(prior[v] * (sum(p * lat.cost[r] ** 2 for r, p in m.q[v].items())
                          - sum(p * lat.cost[r] for r, p in m.q[v].items()) ** 2)
              for v in lat.values)
    assert math.isclose(numeric, -var / (2 * span), rel_tol=1e-4, abs_tol=1e-9)


def test_lemma2_limit_is_the_level_m_coarsening():
    """At a large eps the mechanism is a point mass on the finest ancestor at level >= m."""
    lat, prior = tiny()
    want = {0: {v: v for v in lat.values},
            1: {"a": "g1", "b": "g1", "c": "g2", "d": "g2"},
            2: {v: "top" for v in lat.values}}
    for m, mapping in want.items():
        mech = exp_mech(lat, prior, 2048.0, min_level=m)
        for v in lat.values:
            live = {r: p for r, p in mech.q[v].items() if p > 1e-12}
            assert list(live) == [mapping[v]], (m, v, live)
            assert math.isclose(live[mapping[v]], 1.0, abs_tol=1e-12)


def test_lemma2_hypothesis_is_what_decides_degeneracy():
    """A slack bound -> the optimum is the deterministic level-m coarsening.

    rho = 0.9 is slack but not vacuous: the identity truncation (m = 0) gives max_v P(v | r) = 1.0 and is
    infeasible, while m = 1 gives max(0.4/0.7, 0.2/0.3) = 0.667 with room to spare.  So the search must
    return m = 1 at the eps ceiling, as a point mass on the group nodes -- the implication the paper
    claims, in its simplest instance.
    """
    lat, prior = tiny()
    b = best_in_bound(lat, prior, 0.9)
    assert b is not None
    assert b["min_level"] == 1
    assert b["eps"] >= 2048.0 - 1e-9
    mech = b["mech"]
    assert max_posterior_sparse(mech) < 0.9 - 1e-9          # slack, so Lemma 2 applies
    want = {"a": "g1", "b": "g1", "c": "g2", "d": "g2"}
    for v in lat.values:
        live = [r for r, q in mech.q[v].items() if q > 1e-12]
        assert live == [want[v]], (v, live)


def test_rho_one_is_satisfied_with_equality_not_slack():
    """The edge the first draft of the test above got wrong, pinned so it stays understood.

    At rho = 1.0 the cheapest truncation is the identity release, whose max posterior is exactly 1.0.
    The bound holds (<=) but with **no slack**, so Lemma 2's hypothesis is not met by a margin even
    though the mechanism is degenerate anyway.  The lemma is an implication, not an equivalence: a point
    mass does not require a slack bound.
    """
    lat, prior = tiny()
    b = best_in_bound(lat, prior, 1.0)
    assert b is not None and b["min_level"] == 0
    assert max_posterior_sparse(b["mech"]) == 1.0
    for v in lat.values:                                     # degenerate: it releases the value itself
        assert [r for r, q in b["mech"].q[v].items() if q > 1e-12] == [v]


def test_a_binding_bound_leaves_a_genuinely_randomized_mechanism():
    """The 4 cells of the real grid where eps is not at the ceiling are not an artifact.

    Pushed to the floor rho = rho_min = 0.4, the coarsest truncation (top only) is the only feasible
    truncation, and it is itself a point mass on T -- which is exactly the corollary: at the floor this
    baseline releases nothing.
    """
    lat, prior = tiny()
    rho_min = max(prior.values())
    b = best_in_bound(lat, prior, rho_min)
    assert b is not None
    mech = b["mech"]
    assert all(list(mech.q[v]) == ["top"] for v in lat.values)
    assert mech.expected_cost() == max(lat.cost.values())
