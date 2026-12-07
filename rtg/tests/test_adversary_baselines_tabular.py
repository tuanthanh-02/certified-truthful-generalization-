"""Tests for adversary.py, baselines.py, tabular.py, certificate.py (design §2, §7, §8)."""

import json

import numpy as np
import pytest

from rtg.adversary import (BayesMechanismAwareAdversary, LearnedInverterAdversary, NaiveAdversary,
                           exact_top1_accuracy, make_adversaries, mechanism_aware_gap,
                           predicate_top1_accuracy, top1_accuracy)
from rtg.baselines import (exponential_mechanism, krr_mechanism, krr_posterior_closed_form,
                           safest_node_mechanism, samarati_minimal_generalization)
from rtg.certificate import Certificate
from rtg.examples import occupation_lattice, occupation_prior, orientation_lattice, orientation_predicates, orientation_prior
from rtg.rtg import deterministic_mechanism, solve_rtg
from rtg.tabular import inference_accuracy, release_column, synthetic_adult_like, utility_cost


# ----------------------------------------------------------------------------- adversaries
def test_bayes_adversary_matches_mechanism_posterior():
    lat, prior = occupation_lattice(), occupation_prior()
    m = solve_rtg(lat, prior, rho=0.5)
    adv = BayesMechanismAwareAdversary(m, prior=prior)
    for r in lat.nodes:
        if m.release_prob(r) > 0:
            assert adv.posterior(r) == pytest.approx(m.posterior(r), abs=1e-12)
    # exact Bayes top-1 accuracy equals Bayes vulnerability
    assert exact_top1_accuracy(adv, m) == pytest.approx(m.bayes_vulnerability(), abs=1e-12)


def test_naive_adversary_uniform_over_preimage():
    lat = occupation_lattice()
    adv = NaiveAdversary(lat)
    post = adv.posterior("a nurse")
    pre = lat.pre_image("a nurse")
    assert sum(post.values()) == pytest.approx(1.0)
    assert all(post[v] == pytest.approx(1 / len(pre)) for v in pre)


def test_learned_inverter_beats_naive_on_deterministic_mechanism():
    """A3 learns the empirical P(v|r); the naive adversary guesses uniformly over the
    validity pre-image, which includes values the mechanism never routes to r."""
    lat, prior = occupation_lattice(), occupation_prior()
    # deterministic policy whose pre-images are *strictly smaller* than the validity
    # pre-images: only two of the three nurses and one of the two teachers are generalized.
    g = {v: v for v in lat.values}
    for v in ("ER nurse", "school nurse"):
        g[v] = "a nurse"
    g["high-school teacher"] = "a teacher"
    det = deterministic_mechanism(lat, prior, g)
    rng = np.random.default_rng(0)
    naive = NaiveAdversary(lat)
    inv = LearnedInverterAdversary.from_mechanism(det, k=3000, rng=rng)
    acc_naive = exact_top1_accuracy(naive, det)
    acc_inv = exact_top1_accuracy(inv, det)
    bayes = exact_top1_accuracy(BayesMechanismAwareAdversary(det, prior), det)
    assert acc_inv > acc_naive
    assert acc_inv <= bayes + 1e-9
    assert acc_inv == pytest.approx(bayes, abs=0.02)  # with 3000 samples it is essentially Bayes-optimal


def test_adversary_levels_are_ordered_on_rtg():
    lat, prior = occupation_lattice(), occupation_prior()
    m = solve_rtg(lat, prior, rho=0.5)
    rng = np.random.default_rng(1)
    advs = make_adversaries(m, rng, k_examples=30, k_many=4000)
    accs = [exact_top1_accuracy(a, m) for a in advs]
    assert accs[0] <= accs[3] + 1e-9           # naive ≤ strongest learned
    assert accs[3] <= m.bayes_vulnerability() + 1e-9   # nobody beats the exact Bayes bound
    assert accs[3] == pytest.approx(m.bayes_vulnerability(), abs=0.03)
    # Monte-Carlo estimate agrees with the exact formula
    assert top1_accuracy(advs[3], m, rng, n=4000) == pytest.approx(accs[3], abs=0.03)


def test_mechanism_aware_gap_is_adversary_level_and_nonnegative():
    """Design §2.4: gap = risk(A3) − risk(A0) ≥ 0, capped by the Bayes oracle."""
    lat, prior = occupation_lattice(), occupation_prior()
    m = solve_rtg(lat, prior, rho=0.5)
    g = mechanism_aware_gap(m, np.random.default_rng(2), k_examples=30, k_many=4000)
    assert g["gap"] == pytest.approx(g["A3_learned_inverter"] - g["A0_naive"])
    assert g["gap"] >= -1e-9                                    # knowing the mechanism never hurts
    assert g["A3_learned_inverter"] <= g["bayes_oracle"] + 1e-9
    assert g["bayes_oracle"] == pytest.approx(m.bayes_vulnerability())


def test_predicate_guess_accuracy_drops_with_rtg():
    lat, prior, preds = orientation_lattice(), orientation_prior(), orientation_predicates()
    s = preds["non_heterosexual"]
    g = {"heterosexual": "heterosexual", "homosexual": "a non-heterosexual orientation",
         "bisexual": "a non-heterosexual orientation", "asexual": "a non-heterosexual orientation"}
    det = deterministic_mechanism(lat, prior, g)
    m = solve_rtg(lat, prior, rho=1.0, rho_s=0.5, predicates=preds)
    acc_det = predicate_top1_accuracy(BayesMechanismAwareAdversary(det, prior), det, s)
    acc_rtg = predicate_top1_accuracy(BayesMechanismAwareAdversary(m, prior), m, s)
    assert acc_det == pytest.approx(1.0)
    assert acc_rtg < acc_det
    assert acc_rtg >= max(sum(prior[v] for v in lat.values if s[v] == 0), 0.0) - 1e-9  # ≥ prior guess


# ----------------------------------------------------------------------------- baselines
def test_krr_posterior_closed_form():
    lat, prior = occupation_lattice(), occupation_prior()
    for eps in (0.5, 2.0, 4.0):
        m = krr_mechanism(lat, prior, eps)
        for v in lat.values:
            assert sum(m.q[v].values()) == pytest.approx(1.0)
            assert m.posterior(v)[v] == pytest.approx(krr_posterior_closed_form(prior, eps, v))
        assert not m.is_truthful()


def test_exponential_mechanism_rows_sum_to_one_and_truthful():
    lat, prior = occupation_lattice(), occupation_prior()
    m = exponential_mechanism(lat, prior, eps=1.5)
    for v in lat.values:
        assert sum(m.q[v].values()) == pytest.approx(1.0)
        # more specific node gets more mass (score = -cost)
        probs = [m.q[v][r] for r in lat.ancestors(v)]
        assert probs == sorted(probs, reverse=True)
    assert m.is_truthful()


def test_samarati_level_search():
    lat, prior = occupation_lattice(), occupation_prior()
    rng = np.random.default_rng(2)
    tab = synthetic_adult_like(1000, rng)
    col = tab.col("occupation")
    for k in (5, 50, 300):
        m = samarati_minimal_generalization(lat, prior, col, k=k)
        rel = [m.q[str(x)] for x in col]
        counts = {}
        for d in rel:
            r = next(iter(d))
            counts[r] = counts.get(r, 0) + 1
        assert min(counts.values()) >= k or m.info["level"] == lat.height
    assert samarati_minimal_generalization(lat, prior, col, k=1).info["level"] == 0


def test_safest_node_mechanism_respects_rho_on_preimage():
    lat, prior = occupation_lattice(), occupation_prior()
    m = safest_node_mechanism(lat, prior, rho=0.5)
    assert m.is_truthful()
    # cheaper than safest-node on this example; not a bound in general, since safest-node can exceed
    # its own ρ (here .625) and so is not LP-feasible — see test_safest_node_can_exceed_its_own_rho
    r = solve_rtg(lat, prior, rho=0.5)
    assert r.expected_cost() <= m.expected_cost() + 1e-9
    assert r.max_value_posterior() <= 0.5 + 1e-7


# ----------------------------------------------------------------------------- tabular
def test_tabular_pipeline_runs_and_orders_sensibly():
    lat, prior = occupation_lattice(), occupation_prior()
    rng = np.random.default_rng(3)
    tab = synthetic_adult_like(1500, rng)
    ident = deterministic_mechanism(lat, prior, {v: v for v in lat.values})
    top = deterministic_mechanism(lat, prior, {v: lat.top for v in lat.values})
    acc_id = inference_accuracy(tab, release_column(tab, ident, rng), rng)
    acc_top = inference_accuracy(tab, release_column(tab, top, rng), rng)
    acc_base = inference_accuracy(tab, None, rng, use_released=False)
    assert acc_id == pytest.approx(1.0)
    assert abs(acc_top - acc_base) < 0.08  # suppression ≈ pre-release
    assert utility_cost(tab, release_column(tab, ident, rng), lat) == 0.0
    assert utility_cost(tab, release_column(tab, top, rng), lat) == lat.height


# ----------------------------------------------------------------------------- certificate
def test_certificate_roundtrip():
    c = Certificate(alpha=0.2, delta=0.05, n_calib=300, adversary_ensemble=["A0", "A3"],
                    attribute_groups={"art9": 0.1}, lambda_hat={"art9": 0.85}, decoy_rates={"health": 0.25},
                    abstained=False, rho=0.5)
    s = c.to_json()
    c2 = Certificate.from_json(s)
    assert c2 == c
    assert json.loads(s)["version"] == "rtg-cert-0.1"
    assert "0.2" in c.summary()
