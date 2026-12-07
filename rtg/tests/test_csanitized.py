"""C-sanitized (Sanchez & Batet 2015) on a lattice: what it bounds, and what it does not.

The model is included as the one published formal privacy model for our objects -- documents
generalized under a stated bound.  These tests pin the two claims the paper makes about it, so neither
can drift: its bound does not bound the posterior, and at the vulnerability floor it is silent.
"""
import math

import pytest

from rtg.baselines import (csanitized_for_posterior, csanitized_mechanism, csanitized_thresholds,
                           worst_posterior)
from rtg.lattice import Lattice
from rtg.rtg import solve_rtg


def skewed():
    """Two groups of two, with one value holding most of the mass: a mass threshold and a posterior
    threshold come apart exactly when the prior is skewed."""
    parent = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "A": "T", "B": "T", "T": None}
    valid = set()
    for v in ("a1", "a2", "b1", "b2"):
        n = v
        while n is not None:
            valid.add((n, v))
            n = parent[n]
    lat = Lattice(values=["a1", "a2", "b1", "b2"], nodes=list(parent), parent=parent, valid=valid)
    return lat, {"a1": 0.70, "a2": 0.10, "b1": 0.15, "b2": 0.05}


def test_the_information_a_generalization_carries_is_its_own_surprisal():
    """PMI(v; r) = -log2 P(r) for a truthful r, which is why the model becomes a mass threshold."""
    lat, prior = skewed()
    for alpha in csanitized_thresholds(lat, prior):
        m = csanitized_mechanism(lat, prior, alpha)
        for v in lat.values:
            r = next(x for x, p in m.q[v].items() if p > 0)
            mass = sum(prior[u] for u in lat.pre_image(r))
            pmi = -math.log2(mass)
            assert pmi <= alpha + 1e-9, (v, r, alpha, pmi)
            # and it is the most specific such ancestor: the one below it would break the bound
            below = [x for x in lat.ancestors(v) if x != r and lat.leq(x, r)]
            for x in below:
                m2 = sum(prior[u] for u in lat.pre_image(x))
                assert -math.log2(m2) > alpha + 1e-9, (v, x, alpha)


def test_its_own_bound_does_not_bound_the_posterior():
    """The finding the paper reports: met threshold, posterior above the prior's largest mass."""
    lat, prior = skewed()
    rho_min = max(prior.values())
    offenders = []
    for alpha in csanitized_thresholds(lat, prior):
        m = csanitized_mechanism(lat, prior, alpha)
        only_top = all(next(iter(m.q[v])) == lat.top for v in lat.values)
        if not only_top and worst_posterior(m) > rho_min + 1e-12:
            offenders.append((alpha, worst_posterior(m)))
    assert offenders, "a mass threshold that always bounded the posterior would make the point moot"
    # the paper's example: 0.322 bits disclosed, posterior 0.875 against a prior maximum of 0.70
    m = csanitized_mechanism(lat, prior, 0.322)
    assert worst_posterior(m) > rho_min
    assert m.is_truthful()


def test_at_the_floor_it_releases_only_the_root():
    """Theorem 1 on published prior work: a deterministic mechanism at the vulnerability floor is
    silent.  Measured, not assumed -- the lattice experiment finds this in 9 of 9 families."""
    lat, prior = skewed()
    rho_min = max(prior.values())
    m, alpha = csanitized_for_posterior(lat, prior, rho_min)
    assert m is not None, "releasing the root always meets any bound, so a setting must exist"
    assert all(next(iter(m.q[v])) == lat.top for v in lat.values), (alpha, m.q)


def test_rtg_under_the_same_bound_is_never_dearer():
    """Corollary (integrality gap) applied to this baseline.  The first version of the experiment
    solved RTG with the vulnerability cap as well and so compared it against an easier problem, making
    C-sanitized look cheaper; this pins the comparison that is actually like for like."""
    lat, prior = skewed()
    for rho in (0.70, 0.75, 0.80, 0.90, 1.0):
        cm, _a = csanitized_for_posterior(lat, prior, rho)
        if cm is None:
            continue
        r = solve_rtg(lat, prior, rho)
        if r is None or r.status != "ok":
            continue
        assert r.expected_cost() <= cm.expected_cost() + 1e-9, (rho, r.expected_cost(),
                                                                cm.expected_cost())


def test_alpha_must_be_a_bit_count_but_tolerates_negative_zero():
    lat, prior = skewed()
    with pytest.raises(ValueError):
        csanitized_mechanism(lat, prior, -1.0)
    csanitized_mechanism(lat, prior, -3e-16)      # -log2(1.0) comes back as -0.0
