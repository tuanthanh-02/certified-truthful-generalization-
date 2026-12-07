"""Tests for decoy.py, nesting.py, crc.py (design §4.3–§4.4)."""

import numpy as np
import pytest

from rtg.crc import (crc_select, crc_select_bruteforce, crc_select_groupwise, ensemble_loss, simulate_coverage,
                     synthetic_loss_generator, weighted_crc_select)
from rtg.decoy import decoy_rate, existence_posterior
from rtg.nesting import Candidate, NestedMechanism, is_nonincreasing, monotonize_nonincreasing


# ----------------------------------------------------------------------------- decoy
@pytest.mark.parametrize("p1,rho_e", [(0.2, 0.5), (0.2, 0.3), (0.05, 0.1), (0.4, 0.6)])
def test_decoy_closed_form_hits_equality(p1, rho_e):
    r = decoy_rate(p1, rho_e)
    assert r.feasible
    assert r.achieved_posterior == pytest.approx(rho_e, abs=1e-12)
    assert existence_posterior(p1, r.rate) <= rho_e + 1e-12
    # any smaller rate violates the bound
    assert existence_posterior(p1, r.rate * 0.9) > rho_e


def test_decoy_edge_cases():
    assert decoy_rate(0.2, 1.0).rate == 0.0
    assert decoy_rate(0.0, 0.1).rate == 0.0
    r = decoy_rate(0.2, 0.1)  # below prior: unattainable
    assert not r.feasible and r.rate == 1.0 and r.achieved_posterior == pytest.approx(0.2)
    with pytest.raises(ValueError):
        decoy_rate(1.2, 0.5)


# ----------------------------------------------------------------------------- nesting
def test_nested_mechanism_is_cumulative():
    rng = np.random.default_rng(0)
    cands = [Candidate(f"c{i}", "P1", "health", f"v{i}", float(c), ["a", "b"]) for i, c in enumerate(rng.random(20))]
    nm = NestedMechanism(cands, np.linspace(0, 1, 11))
    sets = nm.edit_sets()
    for a, b in zip(sets, sets[1:]):
        assert a <= b
    assert sets[-1] == {c.cid for c in cands}
    with pytest.raises(AssertionError):
        NestedMechanism(cands, np.linspace(0, 1, 11), tau=lambda lam: lam)  # increasing τ breaks nesting


def test_monotonize_is_suffix_max_and_dominates():
    rng = np.random.default_rng(1)
    L = rng.random((5, 9))
    M = monotonize_nonincreasing(L)
    assert is_nonincreasing(M)
    assert np.all(M >= L - 1e-15)
    for i in range(5):
        for j in range(9):
            assert M[i, j] == pytest.approx(L[i, j:].max())


# ----------------------------------------------------------------------------- CRC
def test_crc_rule_matches_bruteforce():
    rng = np.random.default_rng(2)
    lam = np.linspace(0, 1, 26)
    for _ in range(20):
        L = monotonize_nonincreasing(synthetic_loss_generator(lam, rng, int(rng.integers(20, 200)), noise=0.1))
        alpha = float(rng.uniform(0.05, 0.6))
        res = crc_select(L, lam, alpha)
        assert res.index == crc_select_bruteforce(L, lam, alpha)
        if res.index is not None:
            n = L.shape[0]
            assert (n / (n + 1)) * L[:, res.index].mean() + 1 / (n + 1) <= alpha + 1e-12
            if res.index > 0:
                assert (n / (n + 1)) * L[:, res.index - 1].mean() + 1 / (n + 1) > alpha


def test_crc_rejects_non_monotone():
    lam = np.linspace(0, 1, 5)
    L = np.array([[0.2, 0.5, 0.1, 0.0, 0.0]])
    with pytest.raises(ValueError):
        crc_select(L, lam, 0.3)


def test_crc_simulated_coverage_holds():
    lam = np.linspace(0, 1, 21)
    for alpha in (0.1, 0.2, 0.35):
        sim = simulate_coverage(alpha=alpha, lam_grid=lam, n_cal=150, n_test=1500, trials=200, seed=3, noise=0.05)
        # Theorem 4 is a statement about E[L(λ̂)]: the Monte-Carlo mean must be ≤ α (small slack for MC noise)
        assert sim["mean_realized_risk"] <= alpha + 0.01, sim


def test_crc_groupwise_bonferroni_and_fixed_sequence():
    rng = np.random.default_rng(4)
    lam = np.linspace(0, 1, 21)
    Lg = {g: monotonize_nonincreasing(synthetic_loss_generator(lam, rng, 120)) for g in ("art9", "quasi", "other")}
    bon = crc_select_groupwise(Lg, lam, alpha=0.3, method="bonferroni")
    for g, r in bon.items():
        assert r.alpha == pytest.approx(0.1)
        assert r.index == crc_select_bruteforce(Lg[g], lam, 0.1)
    fs = crc_select_groupwise(Lg, lam, alpha=0.3, method="fixed_sequence", order=["art9", "quasi", "other"])
    assert fs["art9"].index == crc_select_bruteforce(Lg["art9"], lam, 0.3)
    # a group that cannot be certified stops the sequence
    Lg2 = dict(Lg)
    Lg2["quasi"] = np.ones_like(Lg["quasi"])
    fs2 = crc_select_groupwise(Lg2, lam, alpha=0.3, method="fixed_sequence", order=["art9", "quasi", "other"])
    assert fs2["quasi"].index is None and fs2["other"].index is None and fs2["art9"].index is not None


def test_ensemble_loss_is_max_and_more_conservative():
    rng = np.random.default_rng(5)
    lam = np.linspace(0, 1, 21)
    A = monotonize_nonincreasing(synthetic_loss_generator(lam, rng, 100))
    B = monotonize_nonincreasing(synthetic_loss_generator(lam, rng, 100, shift=0.15))
    E = ensemble_loss([A, B])
    assert np.all(E >= A) and np.all(E >= B)
    ra, rb, re = (crc_select(X, lam, 0.25).index for X in (A, B, E))
    assert re >= max(ra, rb)


def test_weighted_crc_reduces_to_unweighted_with_uniform_weights():
    rng = np.random.default_rng(6)
    lam = np.linspace(0, 1, 21)
    L = monotonize_nonincreasing(synthetic_loss_generator(lam, rng, 80))
    for alpha in (0.15, 0.3, 0.5):
        u = crc_select(L, lam, alpha)
        w = weighted_crc_select(L, lam, alpha, weights=np.ones(80))
        assert u.index == w.index
        if u.index is not None:
            assert u.bound_value == pytest.approx(w.bound_value)


def test_weighted_crc_shifts_lambda_when_hard_docs_upweighted():
    rng = np.random.default_rng(8)
    lam = np.linspace(0, 1, 21)
    L = monotonize_nonincreasing(synthetic_loss_generator(lam, rng, 200))
    hard = L[:, 10] > 0.5
    w = np.where(hard, 5.0, 1.0)
    u = crc_select(L, lam, 0.3)
    ww = weighted_crc_select(L, lam, 0.3, weights=w)
    assert ww.index is None or ww.index >= u.index
