"""Tests for rtg/data/adult.py, the Det-OPT baseline, the tabular helpers of E1 and the LP hardening
(row scaling, ghost-mass repair) found while running E1 on real data."""

import itertools
import os

import numpy as np
import pytest

from rtg.baselines import optimal_deterministic_mechanism, safest_node_mechanism
from rtg.data.adult import SENSITIVE, adult_lattice, adult_predicate, empirical_prior, load_adult
from rtg.examples import (occupation_lattice, occupation_prior, orientation_lattice, orientation_predicates,
                          orientation_prior)
from rtg.rtg import Mechanism, _move_ghost_mass_to_top, deterministic_mechanism, solve_rtg
from rtg.tabular import (attacker_predict, lift_to_level, release_column_crn, synthetic_adult_like)

ADULT_RAW = os.path.join(os.path.dirname(__file__), "..", "..", "data", "adult", "raw")


# ----------------------------------------------------------------------------- Adult hierarchies
@pytest.mark.parametrize("column", SENSITIVE)
def test_adult_lattices_valid_and_predicates_total(column):
    lat = adult_lattice(column)
    lat.validate()
    name, s = adult_predicate(column)
    assert set(s) == set(lat.values) and set(s.values()) == {0, 1}
    expected = {"occupation": 14, "education": 16, "marital-status": 7, "native-country": 41}[column]
    assert len(lat.values) == expected


@pytest.mark.skipif(not os.path.exists(os.path.join(ADULT_RAW, "adult.data")), reason="Adult not downloaded")
def test_load_adult_rows_and_priors():
    d = load_adult(ADULT_RAW)
    assert len(d["age"]) == 45222
    for c in SENSITIVE:
        prior = empirical_prior(d[c], adult_lattice(c))
        assert sum(prior.values()) == pytest.approx(1.0)
        assert min(prior.values()) > 0
    assert empirical_prior(d["native-country"], adult_lattice("native-country"))["United-States"] > 0.9


# ----------------------------------------------------------------------------- Det-OPT and safest-node
def _all_deterministic(lat, prior):
    choices = [lat.valid_nodes(v) for v in lat.values]
    for combo in itertools.product(*choices):
        yield deterministic_mechanism(lat, prior, dict(zip(lat.values, combo)))


@pytest.mark.parametrize("frac", [0.0, 0.3, 0.6, 1.0])
def test_detopt_matches_bruteforce_and_bounds_rtg(frac):
    lat, prior, preds = orientation_lattice(), orientation_prior(), orientation_predicates()
    (sname, s), = preds.items()
    rho = max(prior.values()) + frac * (1 - max(prior.values()))
    rho_s = 0.6
    det = optimal_deterministic_mechanism(lat, prior, rho, rho_s, preds)
    assert det.max_value_posterior() <= rho + 1e-9
    assert det.max_predicate_posterior(s) <= rho_s + 1e-9
    feasible = [m.expected_cost() for m in _all_deterministic(lat, prior)
                if m.max_value_posterior() <= rho + 1e-9 and m.max_predicate_posterior(s) <= rho_s + 1e-9]
    assert det.expected_cost() == pytest.approx(min(feasible), abs=1e-9)
    # Prop. 3 refined bound: the LP relaxation is never worse than the best deterministic mechanism
    assert solve_rtg(lat, prior, rho, rho_s, preds).expected_cost() <= det.expected_cost() + 1e-9


def test_safest_node_can_exceed_its_own_rho():
    """The rule checks the validity pre-image, but fewer values may actually be routed to a node."""
    m = safest_node_mechanism(occupation_lattice(), occupation_prior(), 0.5)
    assert m.max_value_posterior() == pytest.approx(0.625, abs=1e-3)
    det = optimal_deterministic_mechanism(occupation_lattice(), occupation_prior(), 0.5)
    assert det.max_value_posterior() <= 0.5 + 1e-9


# ----------------------------------------------------------------------------- LP hardening
def test_ghost_mass_on_identity_node_is_moved_to_top():
    lat, prior = occupation_lattice(), occupation_prior()
    m = solve_rtg(lat, prior, 0.5)
    v = "deputy mayor"
    q = {u: dict(m.q[u]) for u in lat.values}
    q[v] = {r: p * (1 - 1e-8) for r, p in q[v].items()}
    q[v][v] = 1e-8  # tiny mass on the identity node → posterior 1 there
    ghost = Mechanism(lat, prior, q)
    assert ghost.max_value_posterior() == pytest.approx(1.0)
    moved = _move_ghost_mass_to_top(ghost, 0.5, None, None)
    assert moved == [v]
    assert ghost.max_value_posterior() <= 0.5 + 1e-6
    assert sum(ghost.q[v].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("frac", [0.05, 0.2, 0.5, 0.8])
def test_support_within_vertex_bound(frac):
    """Thm 2(a) at a vertex: |support| ≤ |V| + #tight posterior rows at nodes with P(r) > 0."""
    for lat, prior in ((occupation_lattice(), occupation_prior()), (orientation_lattice(), orientation_prior())):
        rho = max(prior.values()) + frac * (1 - max(prior.values()))
        m = solve_rtg(lat, prior, rho)
        tight = 0
        for r in lat.nodes:
            pr = m.release_prob(r)
            if pr > 1e-12:
                tight += sum(1 for v in lat.values if m.joint(v, r) > 0 and m.joint(v, r) >= rho * pr - 1e-7 * pr)
        assert len(m.support()) <= len(lat.values) + tight


# ----------------------------------------------------------------------------- tabular helpers
def test_release_crn_matches_q_and_pairs_rows():
    lat, prior = occupation_lattice(), occupation_prior()
    m = solve_rtg(lat, prior, 0.5)
    rng = np.random.default_rng(0)
    n = 40000
    vals = np.array(["backend engineer"] * n, dtype=object)
    u = rng.random(n)
    rel = release_column_crn(vals, m, u)
    for r, p in m.q["backend engineer"].items():
        assert np.mean(rel == r) == pytest.approx(p, abs=0.01)
    assert np.array_equal(rel, release_column_crn(vals, m, u))
    ident = release_column_crn(vals, deterministic_mechanism(lat, prior, {v: v for v in lat.values}), u)
    assert np.all(ident == "backend engineer")


def test_lift_to_level_monotone():
    lat = occupation_lattice()
    rel = np.array(["ICU nurse", "a nurse", "a healthcare worker", "a person"], dtype=object)
    assert list(lift_to_level(lat, rel, 0)) == list(rel)
    lifted = [lift_to_level(lat, rel, lev) for lev in range(lat.height + 1)]
    for a, b in zip(lifted, lifted[1:]):
        assert all(lat.leq(x, y) for x, y in zip(a, b))
    assert set(lifted[-1]) == {lat.top}


@pytest.mark.parametrize("kind", ["logreg", "hgb"])
def test_attacker_predict_identity_release_is_exact(kind):
    rng = np.random.default_rng(1)
    t = synthetic_adult_like(1500, rng)
    tr, te = np.arange(900), np.arange(900, 1500)
    pred = attacker_predict(t, t.col(t.sensitive), tr, te, kind)
    assert np.mean(pred == t.col(t.sensitive)[te]) > 0.99
    qi_only = attacker_predict(t, None, tr, te, kind)
    assert np.mean(qi_only == t.col(t.sensitive)[te]) < 0.9
