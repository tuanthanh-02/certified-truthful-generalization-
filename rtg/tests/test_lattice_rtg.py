"""Tests for lattice.py and rtg.py (design §2–§4.2, Proposition 1, Theorem 2, Proposition 3)."""

import numpy as np
import pytest

from rtg.examples import (health_lattice, health_predicates, health_prior, occupation_lattice,
                          occupation_prior, orientation_lattice, orientation_predicates, orientation_prior)
from rtg.lattice import Lattice
from rtg.rtg import (build_lp, deterministic_mechanism, feasible_thresholds, most_specific_mechanism,
                     randomization_gap, solve_rtg, sparsity_report, top_mechanism)

TOL = 1e-7


# ----------------------------------------------------------------------------- lattice
def test_lattice_monotonicity_and_cost():
    for lat in (occupation_lattice(), orientation_lattice(), health_lattice()):
        assert lat.check_validity_monotone() == []
        assert lat.check_cost_monotone() == []
        assert lat.cost[lat.top] == lat.height
        for v in lat.values:
            assert lat.cost[v] == 0.0
            assert lat.most_specific_valid(v) == v
            assert lat.is_valid(lat.top, v)


def test_lattice_detects_non_monotone_validity():
    lat = orientation_lattice()
    lat.valid.discard(("a sexual orientation", "asexual"))
    assert any("top not valid" in e or "not valid" in e for e in lat.check_validity_monotone())


def test_lattice_json_roundtrip():
    lat = occupation_lattice()
    lat2 = Lattice.from_json(lat.to_json())
    assert lat2.nodes == lat.nodes and lat2.valid == lat.valid and lat2.cost == lat.cost


def test_from_tree_rejects_two_parents():
    with pytest.raises(ValueError):
        Lattice.from_value_paths({"a": ["x", "root"], "b": ["x", "y", "root"]})


# ----------------------------------------------------------------------------- LP matrices
def test_lp_matrix_shapes_and_indexing():
    lat, prior = orientation_lattice(), orientation_prior()
    lp = build_lp(lat, prior, rho=0.5, rho_s=0.5, predicates=orientation_predicates())
    K = len(lp.pairs)
    n_pred_rows = sum(1 for lbl in lp.row_labels if lbl.startswith("pred"))
    assert lp.A_eq.shape == (len(lat.values), K)
    assert lp.A_ub.shape[0] == K + n_pred_rows
    assert np.allclose(lp.A_eq.sum(axis=1), [len(lat.valid_nodes(v)) for v in lat.values])
    # value-posterior rows are scaled by 1/π(v): own coefficient 1-ρ, others -ρ π(v')/π(v)
    for i, (v, r) in enumerate(lp.pairs):
        row = lp.A_ub[i]
        assert row[lp.index[(v, r)]] == pytest.approx(1 - 0.5)
        for v2 in lat.pre_image(r):
            if v2 != v:
                assert row[lp.index[(v2, r)]] == pytest.approx(-0.5 * prior[v2] / prior[v])


# ----------------------------------------------------------------------------- LP solutions
@pytest.mark.parametrize("rho_frac,rho_s_frac", [(1.0, None), (0.6, None), (0.4, 0.5), (1.0, 0.3), (0.35, 0.35)])
def test_rtg_solution_satisfies_constraints_examples(rho_frac, rho_s_frac):
    """ρ is placed on the feasible range [max π, 1] (Proposition 3): ρ = maxπ + frac·(1 - maxπ);
    likewise ρ_s on [P(s), 1]."""
    for lat, prior, preds in (
        (occupation_lattice(), occupation_prior(), None),
        (orientation_lattice(), orientation_prior(), orientation_predicates()),
        (health_lattice(), health_prior(), health_predicates()),
    ):
        pmax = max(prior.values())
        rho = pmax + rho_frac * (1.0 - pmax)
        rho_s = None
        if rho_s_frac is not None and preds:
            ps = max(sum(prior[v] for v in lat.values if s.get(v, 0) == 1) for s in preds.values())
            rho_s = ps + rho_s_frac * (1.0 - ps)
        m = solve_rtg(lat, prior, rho=rho, rho_s=rho_s, predicates=preds if rho_s else None)
        assert m.status == "ok", m.info
        chk = m.check_constraints(rho, rho_s, preds if rho_s else None, tol=TOL)
        assert chk["ok"] == 1.0, chk
        assert m.is_truthful()
        assert m.max_value_posterior() <= rho + 1e-6
        if rho_s and preds:
            for s in preds.values():
                assert m.max_predicate_posterior(s) <= rho_s + 1e-6


def _random_lattice(rng, n_values=8, depth=3):
    paths = {}
    for i in range(n_values):
        chain = [f"L{d}_{rng.integers(0, max(1, 2 ** (depth - d - 1)))}" for d in range(depth - 1)] + ["root"]
        # ensure tree consistency by making the chain a prefix structure keyed on the first node
        paths[f"v{i}"] = chain
    # repair into a consistent tree: node name encodes its full path
    fixed = {}
    for v, chain in paths.items():
        names = []
        for d in range(len(chain)):
            names.append("/".join(chain[d:]))
        fixed[v] = names
    return Lattice.from_value_paths(fixed)


def test_rtg_random_lattices():
    rng = np.random.default_rng(7)
    for trial in range(12):
        lat = _random_lattice(rng)
        p = rng.dirichlet(np.ones(len(lat.values)) * 0.7)
        prior = {v: float(x) for v, x in zip(lat.values, p)}
        rho = float(rng.uniform(max(prior.values()), 1.0))
        m = solve_rtg(lat, prior, rho=rho)
        assert m.status == "ok", (trial, m.info)
        assert m.check_constraints(rho, tol=TOL)["ok"] == 1.0
        assert m.is_truthful()


def test_rho_one_recovers_most_specific():
    lat, prior = occupation_lattice(), occupation_prior()
    m = solve_rtg(lat, prior, rho=1.0)
    ident = most_specific_mechanism(lat, prior)
    assert m.expected_cost() == pytest.approx(0.0, abs=1e-9)
    for v in lat.values:
        assert m.q[v].get(v, 0.0) == pytest.approx(1.0, abs=1e-9)
    assert ident.expected_cost() == 0.0


def test_infeasible_falls_back_to_top():
    lat, prior = orientation_lattice(), orientation_prior()
    # rho below max prior: impossible (even ⊤ has posterior 0.9 for heterosexual)
    m = solve_rtg(lat, prior, rho=0.5)
    assert m.status == "infeasible_fallback_top"
    assert all(m.q[v] == {lat.top: 1.0} for v in lat.values)
    assert m.info["feasible_top"] is False


def test_feasibility_threshold_top_mechanism():
    """Proposition 3: ρ ≥ max π and ρ_s ≥ P(s) ⇒ feasible (⊤ is a feasible point)."""
    lat, prior, preds = orientation_lattice(), orientation_prior(), orientation_predicates()
    s = preds["non_heterosexual"]
    ps = sum(prior[v] for v in lat.values if s[v] == 1)
    m = solve_rtg(lat, prior, rho=max(prior.values()) + 1e-9, rho_s=ps + 1e-9, predicates=preds)
    assert m.status == "ok"
    assert m.expected_cost() <= top_mechanism(lat, prior).expected_cost() + 1e-9


def test_cost_monotone_in_rho():
    """Theorem 2(b): tighter ρ ⇒ higher (or equal) optimal cost."""
    lat, prior = occupation_lattice(), occupation_prior()
    costs = [solve_rtg(lat, prior, rho=b).expected_cost() for b in (1.0, 0.8, 0.6, 0.5, 0.4, 0.3)]
    assert all(c2 >= c1 - 1e-9 for c1, c2 in zip(costs, costs[1:]))


def test_support_sparsity_bound():
    """Theorem 2(a): support ≤ |V| + number of posterior constraints that can be active (≤ K + |R||S|)."""
    lat, prior = occupation_lattice(), occupation_prior()
    m = solve_rtg(lat, prior, rho=0.5)
    rep = sparsity_report(m)
    assert rep["support_size"] <= len(lat.values) + m.info["n_ub_rows"]
    assert rep["support_size"] < m.info["n_vars"]  # genuinely sparse


# ----------------------------------------------------------------------------- Proposition 1
def test_proposition1_homogeneous_preimage():
    lat, prior, preds = orientation_lattice(), orientation_prior(), orientation_predicates()
    s = preds["non_heterosexual"]
    g = {"heterosexual": "heterosexual", "homosexual": "a non-heterosexual orientation",
         "bisexual": "a non-heterosexual orientation", "asexual": "a non-heterosexual orientation"}
    det = deterministic_mechanism(lat, prior, g)
    assert det.max_predicate_posterior(s) == pytest.approx(1.0)
    assert det.predicate_posterior("a non-heterosexual orientation", s) == pytest.approx(1.0)
    for rho_s in (0.9, 0.5, 0.2):
        m = solve_rtg(lat, prior, rho=1.0, rho_s=rho_s, predicates=preds)
        assert m.status == "ok"
        assert m.max_predicate_posterior(s) <= rho_s + 1e-7
        gap = randomization_gap(det, m, predicate=s)
        assert gap["max_pred_post_det"] > gap["max_pred_post_rtg"]
        assert gap["gap_predicate"] >= -1e-9
    # Bayes vulnerability of det equals Σ_r max_{v∈Pre(r)} π(v)
    assert det.bayes_vulnerability() == pytest.approx(0.9 + 0.045)


def test_cover_mass_matches_closed_form():
    """With ρ=1 and one predicate, the LP must send hetero mass h to ⊤ with
    m/(m+h) ≤ ρ_s, i.e. h ≥ m(1-ρ_s)/ρ_s where m = minority mass (all of it,
    since minority identity nodes violate the bound).  Check the LP finds that."""
    lat, prior, preds = orientation_lattice(), orientation_prior(), orientation_predicates()
    for rho_s in (0.5, 0.2):
        m = solve_rtg(lat, prior, rho=1.0, rho_s=rho_s, predicates=preds)
        minority = sum(prior[v] for v in lat.values if v != "heterosexual")
        h_needed = minority * (1 - rho_s) / rho_s
        h_found = prior["heterosexual"] * m.q["heterosexual"].get(lat.top, 0.0)
        assert h_found == pytest.approx(h_needed, abs=1e-6)


def test_feasible_thresholds_and_degenerate_flag():
    """Proposition 3 floors are reported, and ρ at the floor degenerates to ⊤.

    The degenerate endpoint must be *visible* (``info["degenerate_top"]``) so
    that it is not reported as a frontier point (design §8, ρ grid note).
    """
    lat, prior = occupation_lattice(), occupation_prior()
    rho_min = feasible_thresholds(prior)["beta_min"]
    assert rho_min == pytest.approx(max(prior.values()))
    m_floor = solve_rtg(lat, prior, rho=rho_min)
    assert m_floor.info["degenerate_top"]
    assert m_floor.expected_cost() == pytest.approx(top_mechanism(lat, prior).expected_cost())
    assert not solve_rtg(lat, prior, rho=1.0).info["degenerate_top"]
    prior_o, preds_o = orientation_prior(), orientation_predicates()
    th = feasible_thresholds(prior_o, preds_o)
    assert th["beta_min"] == pytest.approx(0.90)
    assert th["rho_s_min[non_heterosexual]"] == pytest.approx(0.04 + 0.045 + 0.015)


# ----------------------------------------------------------------------- sparse LP (§4.3)
def test_sparse_lp_has_two_coefficients_per_posterior_row():
    from rtg.rtg import build_lp_sparse

    lat, prior = orientation_lattice(), orientation_prior()
    preds = orientation_predicates()
    lp = build_lp_sparse(lat, prior, rho=0.5, rho_s=0.5, predicates=preds)
    K, N = len(lp.pairs), lp.n_mass
    assert N == len(lat.nodes) and lp.A_ub.shape[1] == K + N and lp.c.shape == (K + N,)
    assert np.allclose(lp.c[K:], 0.0)                      # the mass variables carry no cost
    A = lp.A_ub.toarray()
    for i, lbl in enumerate(lp.row_labels):
        if lbl.startswith("post"):
            assert np.count_nonzero(A[i]) == 2, lbl
    # the stochastic rows come first, then one definition of m_r per node
    assert lp.A_eq.shape == (len(lat.values) + N, K + N)
    assert np.allclose(lp.b_eq[:len(lat.values)], 1.0) and np.allclose(lp.b_eq[len(lat.values):], 0.0)


@pytest.mark.parametrize("rho_s", [None, 0.6])
def test_sparse_and_dense_lp_agree(rho_s):
    """§4.3: substituting m_r leaves the feasible set in q unchanged, so the optimum is the same."""
    cases = [(orientation_lattice(), orientation_prior(), orientation_predicates()),
             (occupation_lattice(), occupation_prior(), None),
             (health_lattice(), health_prior(), health_predicates())]
    for lat, prior, preds in cases:
        rho = min(1.0, feasible_thresholds(prior)["beta_min"] + 0.15)
        kw = dict(rho=rho, rho_s=rho_s, predicates=preds if rho_s is not None else None)
        dense = solve_rtg(lat, prior, sparse=False, **kw)
        sp = solve_rtg(lat, prior, sparse=True, **kw)
        assert dense.status == sp.status
        if dense.status == "ok":
            assert abs(dense.info["objective"] - sp.info["objective"]) < 1e-9
            assert sp.info["check"]["ok"] == 1.0
            # the sparse matrix grows with the number of pairs, not with their square: 2 per posterior row,
            # at most one predicate row per (node, s), and K + N + K in the equalities
            K, N = sp.info["n_vars"], sp.info["n_mass_vars"]
            assert sp.info["nnz"] <= 5 * K + N
            # m_r is what it is defined to be, in the solution
            for r in lat.nodes:
                mass = sum(prior[v] * sp.q[v].get(r, 0.0) for v in lat.values)
                for v in lat.values:
                    if sp.q[v].get(r, 0.0) > 0:
                        assert prior[v] * sp.q[v][r] <= rho * mass + TOL


def test_solve_rtg_picks_the_sparse_build_by_size():
    from rtg.rtg import SPARSE_FROM

    lat, prior = occupation_lattice(), occupation_prior()
    rho = min(1.0, feasible_thresholds(prior)["beta_min"] + 0.15)
    small = solve_rtg(lat, prior, rho)
    assert sum(1 for v in lat.values for r in lat.nodes if lat.is_valid(r, v)) < SPARSE_FROM
    assert small.info["sparse_lp"] is False and small.info["n_mass_vars"] == 0
    assert solve_rtg(lat, prior, rho, sparse=True).info["sparse_lp"] is True
    # which build is smaller depends on the lattice's shape, not only on its size, so SPARSE_FROM is a
    # pragmatic default: on the orientation lattice (5 values) the mass variables cost more than they save.
    small_lat, small_prior = orientation_lattice(), orientation_prior()
    b2 = min(1.0, feasible_thresholds(small_prior)["beta_min"] + 0.15)
    assert (solve_rtg(small_lat, small_prior, b2, sparse=True).info["nnz"]
            > solve_rtg(small_lat, small_prior, b2, sparse=False).info["nnz"])
