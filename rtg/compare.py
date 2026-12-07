"""The one place the price of determinism is measured.  Match at the posterior, never at ρ.

RTG's max value posterior sits at ρ exactly; Det-OPT's integral solution usually overshoots to something
lower, i.e. it buys *more* protection for its higher cost.  Comparing the two "at ρ" therefore credits RTG
with a saving that is partly just a weaker guarantee.  I wrote that comparison three times in one session
and got it wrong twice, each time in the direction that flattered RTG, so it lives here now and the
experiments import it.

The protocol:

1. solve Det-OPT at ρ and read the posterior ``p`` it *achieved*;
2. re-solve RTG at ``max(p, ρ_min)`` — the same protection, since ρ_min is the floor below which no
   mechanism is feasible;
3. report ``cost(Det-OPT) − cost(RTG)``.

``certified`` is the part that makes the number safe to publish: the MILP's dual bound proves Det-OPT's
cost is optimal, so the saving is against the *best* deterministic truthful mechanism under that bound and
not merely against whatever the solver happened to find.  A solver that stops early returns a *higher*
cost, which inflates the saving — the dangerous direction — so a cell without ``certified`` is not a
measurement and the caller must say so.
"""

from typing import Dict, Optional

import numpy as np

from .baselines import deterministic_mechanism
from .lattice import Lattice
from .rtg import build_lp, build_lp_sparse, feasible_thresholds, solve_rtg

GAP_TOL = 1e-3          # relative gap below which the MILP's incumbent counts as proven optimal

# Families whose lattice admits no non-trivial truthful mechanism at all, so no mechanism — deterministic
# or randomized — can release a single bit and reporting them as a result is meaningless.  They are kept in
# the build (the degeneracy is itself worth stating) and excluded from the comparison tables by default.
#
# R1's ETHNIC has 7 values and exactly one intermediate node, whose pre-image is *all seven* — identical to
# ⊤.  So every mechanism must choose between releasing the value itself (P(v|r) = 1, infeasible for any
# ρ < 1) and a node whose posterior equals the prior (zero bits).  There is no partition of V to optimise
# over.  This is why ETHNIC showed a gain of exactly 0 on every axis of both sweeps; the earlier reading —
# that it was the most skewed and smallest family, and so refuted a "deeper lattice wins" hypothesis — was
# wrong, as skew has nothing to do with it.  Seven values is too few to group into regions that would mean
# anything, so the family is dropped rather than redesigned (unlike HEALTH, whose chapter layer was fixed).
DEGENERATE_FAMILIES = {"ETHNIC"}


def reportable(families):
    """``families`` minus the ones whose lattice makes any result vacuous (``DEGENERATE_FAMILIES``).

    Name-based, and therefore only safe within R1: ``OCCUPATION`` exists in **both** R1 and R2 with
    different lattices, so a name added here for one instance would silently drop the other's.  Prefer
    ``reportable_lattices`` wherever the lattices themselves are in hand.
    """
    return [f for f in families if f not in DEGENERATE_FAMILIES]


def degenerate_reason(lattice):
    """Why this lattice admits no non-trivial truthful mechanism, or None if it does.

    The condition is structural, not a judgement: a release node is useful only if its pre-image has
    more than one value (otherwise releasing it identifies the value, so P(v|r) = 1 and no rho < 1
    admits it) and fewer than all of them (otherwise it is a relabelling of top and releases nothing).
    With no such node every mechanism must choose between those two, so no bit can be released at any
    rho < 1 by *any* mechanism, deterministic or randomized, and a row for it in a comparison table
    says nothing about the comparison.

    Derived rather than listed because the name list cannot distinguish R1's OCCUPATION from R2's, and
    because a new benchmark should not need a human to curate it.  On R1 it reproduces
    ``DEGENERATE_FAMILIES`` exactly, which ``rtg/tests/test_degeneracy.py`` pins.
    """
    n = len(lattice.values)
    useful = [r for r in lattice.nodes
              if r != lattice.top and 1 < sum((r, v) in lattice.valid for v in lattice.values) < n]
    if useful:
        return None
    inter = [r for r in lattice.nodes if r != lattice.top and r not in set(lattice.values)]
    return (f"no usable release node: {len(lattice.values)} values, {len(lattice.nodes)} nodes, "
            f"{len(inter)} intermediate node(s), none of whose pre-image is a proper subset of V with "
            f"more than one value")


def reportable_lattices(lattices):
    """``{family: lattice}`` split into the families worth comparing and ``{family: reason}``."""
    reasons = {f: degenerate_reason(lat) for f, lat in lattices.items()}
    return ([f for f in sorted(lattices) if reasons[f] is None],
            {f: r for f, r in reasons.items() if r is not None})


class Comparison:
    """One (lattice, prior, ρ) cell: Det-OPT against RTG at the posterior Det-OPT achieved."""

    __slots__ = ("family", "rho", "rho_min", "det_cost", "det_post", "det_bound", "rtg_cost",
                 "rtg_post", "certified", "seconds", "status", "det_mech", "rtg_mech")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    @property
    def saved(self) -> Optional[float]:
        if self.det_cost is None or self.rtg_cost is None:
            return None
        return self.det_cost - self.rtg_cost

    @property
    def saved_pct(self) -> Optional[float]:
        s = self.saved
        return None if s is None or not self.det_cost else 100.0 * s / self.det_cost

    def as_dict(self) -> Dict:
        d = {k: getattr(self, k) for k in self.__slots__ if not k.endswith("_mech")}
        d["saved"], d["saved_pct"] = self.saved, self.saved_pct
        return d


def compare(lattice: Lattice, prior: Dict[str, float], rho: float, *, family: str = "",
            sparse: bool = False, time_limit: float = 120.0) -> Comparison:
    """Det-OPT vs RTG at matched posterior.  ``sparse`` for lattices where the dense value rows blow up."""
    import time
    from scipy.optimize import Bounds, LinearConstraint, milp

    t0 = time.time()
    bmin = feasible_thresholds(prior)["beta_min"]
    lp = (build_lp_sparse if sparse else build_lp)(lattice, prior, rho, None, None)
    cons = [LinearConstraint(lp.A_eq, lp.b_eq, lp.b_eq)]
    if lp.A_ub.shape[0]:
        cons.append(LinearConstraint(lp.A_ub, -np.inf, lp.b_ub))
    integrality = np.zeros(lp.c.shape[0])
    integrality[:len(lp.pairs)] = 1          # only q(r|v) is binary; build_lp_sparse adds continuous m_r
    res = milp(lp.c, constraints=cons, integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    bound = getattr(res, "mip_dual_bound", None)
    if res.status != 0 or res.x is None:
        return Comparison(family=family, rho=rho, rho_min=bmin, det_bound=bound, certified=False,
                          status=f"no incumbent (status={res.status})", seconds=time.time() - t0)
    g = {v: r for k, (v, r) in enumerate(lp.pairs) if res.x[k] > 0.5}
    det = deterministic_mechanism(lattice, prior, g, name="DetOPT")
    det_cost, det_post = det.expected_cost(), det.max_value_posterior()
    rtg = solve_rtg(lattice, prior, max(det_post, bmin))
    certified = bound is not None and abs(det_cost - bound) < GAP_TOL * max(1.0, abs(det_cost))
    return Comparison(family=family, rho=rho, rho_min=bmin, det_cost=det_cost, det_post=det_post,
                      det_bound=bound, rtg_cost=rtg.expected_cost(), rtg_post=rtg.max_value_posterior(),
                      certified=certified, seconds=time.time() - t0, det_mech=det, rtg_mech=rtg,
                      status="optimal" if certified else "incumbent only")


def rho_at(prior: Dict[str, float], room: float) -> float:
    """ρ placed ``room`` of the way from ρ_min (= max π) up to 1 — the axis the sweeps vary."""
    bmin = feasible_thresholds(prior)["beta_min"]
    return min(0.999, bmin + room * (1.0 - bmin))


def gains(mech, lattice: Lattice, prior: Dict[str, float]) -> Dict[str, float]:
    """The axes beyond E[cost], for one mechanism.  Both rows of a comparison get the same function.

    ``suppressed`` is the share of values the mechanism sends to ⊤ with probability 1 — it says nothing
    at all about those values, and a deterministic mechanism under a tight bound often has no choice.
    ``mutual_information`` is what a legitimate reader gets, in bits.  The two can diverge: spreading mass
    over several nodes instead of suppressing adds noise of its own, and on R1's NATIONALITY that costs
    more information than the suppression it avoids.

    ``worst_value_cost`` = max_v E[cost | v] is reported but **should not be read as an axis**: it ties for
    both rows in every cell of both sweeps (0/54/0 on R1, 0/28/0 on Adult), and the reason is saturation,
    not a property of randomization.  The max hits cost(⊤) as soon as *one* value is fully suppressed, so
    it cannot tell one victim from thirty-one: on Adult native-country at room 0.2 both rows read 3.000
    while Det-OPT has 31 of 41 values at that ceiling and RTG has 8.  ``worst_value_share`` is the count
    behind the max — the share of values attaining it — and it is the one that moves.  Note that where the
    ceiling *is* cost(⊤) it coincides with ``suppressed``; it differs only below the ceiling, which is why
    both are kept.  ``cost_p90`` is the 90th percentile of the same per-value distribution, a tail that
    does not saturate at all.

    Higher mutual information at the same posterior means a legitimate reader gets more; it also means an
    attacker does.  That is why the *guarantee* is max P(v|r) and this is *utility*: the comparison is only
    fair because both rows sit at the same posterior.  Nothing here bounds mutual information.
    """
    import math

    top = lattice.top
    per_value = {v: sum(p * lattice.cost[r] for r, p in mech.q[v].items()) for v in lattice.values}
    suppressed = sum(1 for v in lattice.values if mech.q[v].get(top, 0.0) > 1 - 1e-9)
    mi = 0.0
    for r in lattice.nodes:
        pr_r = mech.release_prob(r)
        if pr_r <= 1e-12:
            continue
        for v in lattice.values:
            joint = prior[v] * mech.q[v].get(r, 0.0)
            if joint > 1e-15:
                mi += joint * math.log2(joint / (prior[v] * pr_r))
    worst = max(per_value.values())
    at_worst = sum(1 for c in per_value.values() if c > worst - 1e-9)
    ordered = sorted(per_value.values())
    p90 = ordered[min(len(ordered) - 1, int(math.ceil(0.9 * len(ordered))) - 1)]
    return {"cost": mech.expected_cost(), "worst_value_cost": worst,
            "worst_value_share": at_worst / len(lattice.values), "cost_p90": p90,
            "suppressed": suppressed / len(lattice.values), "mutual_information": mi,
            "bayes_vulnerability": mech.bayes_vulnerability()}
