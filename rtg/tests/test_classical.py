"""The Tier A baselines: ℓ-diversity, t-closeness and β-likeness as MILPs on the same lattice."""

import itertools
import random

import pytest

from rtg.classical import MODELS, build_milp_classical, solve_classical
from rtg.compare import gains
from rtg.lattice import Lattice
from rtg.rtg import deterministic_mechanism, feasible_thresholds, solve_rtg

TOY = {"any": {"A": ["a1", "a2"], "B": ["b1", "b2", "b3"]}}


def _lat():
    return Lattice.from_tree(TOY)


def _priors(n=8, seed=11):
    rng = random.Random(seed)
    for _ in range(n):
        w = {v: rng.uniform(0.2, 3.0) for v in _lat().values}
        tot = sum(w.values())
        yield {v: x / tot for v, x in w.items()}


def _every_partition(lat):
    choices = [lat.ancestors(v, inclusive=True) for v in lat.values]
    for combo in itertools.product(*choices):
        yield dict(zip(lat.values, combo))


def test_t_closeness_under_variational_distance_is_exactly_a_minimum_class_mass():
    """The reduction the module's docstring claims, checked on every deterministic mechanism.

    D(P(·|r), π) = 1 − m_r for a partition, so t-closeness(t) ⟺ every non-empty class has mass ≥ 1 − t.
    If this ever fails, ``build_milp_classical``'s tcloseness block is solving a different problem than the
    one the paper names.
    """
    lat = _lat()
    worst = 0.0
    for prior in _priors():
        for g in _every_partition(lat):
            for r in set(g.values()):
                pre = [v for v in lat.values if g[v] == r]
                mass = sum(prior[v] for v in pre)
                if mass <= 0:
                    continue
                d = 0.5 * sum(abs((prior[v] / mass if g[v] == r else 0.0) - prior[v])
                              for v in lat.values)
                worst = max(worst, abs(d - (1.0 - mass)))
    assert worst < 1e-12, f"the reduction is off by {worst:.3e}"


@pytest.mark.parametrize("model,param", [("ldiversity", 2), ("ldiversity", 3),
                                         ("tcloseness", 0.5), ("tcloseness", 0.8),
                                         ("blikeness", 0.5), ("blikeness", 2.0)])
def test_each_baseline_is_optimal_for_its_own_constraint(model, param):
    """The MILP matches brute force over every deterministic mechanism, so the baseline is not a straw man.

    A baseline the paper beats is only interesting if it is the *best* member of its class, which is why
    this is checked against exhaustive enumeration rather than against a greedy heuristic.
    """
    lat = _lat()
    for prior in _priors(n=4):
        res = solve_classical(lat, prior, model, param, time_limit=60.0)
        feasible = []
        for g in _every_partition(lat):
            ok = True
            for r in set(g.values()):
                pre = [v for v in lat.values if g[v] == r]
                mass = sum(prior[v] for v in pre)
                if model == "ldiversity":
                    ok &= len(pre) >= param
                elif model == "tcloseness":
                    ok &= mass >= 1.0 - param - 1e-9
                else:
                    ok &= all(prior[v] / mass <= (1.0 + param) * prior[v] + 1e-9 for v in pre)
                if not ok:
                    break
            if ok:
                feasible.append(deterministic_mechanism(lat, prior, g).expected_cost())
        if not feasible:
            assert res.mech is None or res.status.startswith("no incumbent")
            continue
        assert res.mech is not None, f"{model}({param}) found nothing although {len(feasible)} partitions fit"
        assert res.cost == pytest.approx(min(feasible), abs=1e-7), (
            f"{model}({param}) returned {res.cost:.6f}, brute force says {min(feasible):.6f}")


@pytest.mark.parametrize("model,param", [("ldiversity", 2), ("tcloseness", 0.6), ("blikeness", 1.0)])
def test_rtg_undercuts_each_baseline_at_the_posterior_that_baseline_achieves(model, param):
    """The corrected Tier A statement: cost(RTG @ p(b)) ≤ cost(Det-OPT @ p(b)) ≤ cost(b), only at p(b).

    The middle inequality holds because ``b`` is itself a feasible point of the Det-OPT MILP at p(b); the
    left one because the RTG LP relaxes that MILP.  Neither holds at a shared ρ, which is why the protocol
    reads every baseline at its own posterior.
    """
    lat = _lat()
    for prior in _priors(n=5, seed=4):
        res = solve_classical(lat, prior, model, param, time_limit=60.0)
        if res.mech is None:
            continue
        bmin = feasible_thresholds(prior)["beta_min"]
        p_b = max(res.posterior, bmin)
        rtg = solve_rtg(lat, prior, p_b)
        assert rtg.status == "ok"
        assert rtg.expected_cost() <= res.cost + 1e-7, (
            f"RTG at the baseline's own posterior {p_b:.4f} costs {rtg.expected_cost():.6f} "
            f"> {model}({param})'s {res.cost:.6f}")
        assert rtg.max_value_posterior() <= p_b + 1e-7


def test_a_classical_baseline_can_leak_more_than_its_cost_suggests():
    """None of the three bounds max P(v|r), so the posterior each achieves has to be measured, not assumed.

    This is the fact that makes the matched-posterior protocol necessary rather than merely tidy: a
    baseline can be cheap *because* it is leaky, and reading it at a nominal ρ would credit it with a
    guarantee it never had.
    """
    lat = _lat()
    prior = {"a1": 0.40, "a2": 0.30, "b1": 0.15, "b2": 0.10, "b3": 0.05}
    seen = {}
    for model, param in (("ldiversity", 2), ("tcloseness", 0.7), ("blikeness", 3.0)):
        res = solve_classical(lat, prior, model, param, time_limit=60.0)
        assert res.mech is not None
        seen[model] = (res.cost, res.posterior)
    bmin = feasible_thresholds(prior)["beta_min"]
    # at least one baseline sits strictly above ρ_min in posterior while costing less than the top
    leaky = [m for m, (c, p) in seen.items() if p > bmin + 1e-9 and c < lat.cost[lat.top] - 1e-9]
    assert leaky, f"expected a cheap-but-leaky baseline among {seen}"


def test_the_used_indicator_is_binary_and_only_where_the_model_needs_it():
    """β-likeness needs no class indicator; the other two must not constrain an empty class."""
    lat = _lat()
    prior = {v: 1.0 / len(lat.values) for v in lat.values}
    widths = {}
    for model in MODELS:
        lp, integrality = build_milp_classical(lat, prior, model, 2 if model == "ldiversity" else 0.5)
        widths[model] = lp.c.shape[0]
        assert integrality.shape[0] == lp.c.shape[0]
        assert set(integrality[:len(lp.pairs)]) == {1.0}
    n = len(lat.nodes)
    assert widths["blikeness"] + n == widths["ldiversity"] == widths["tcloseness"]
