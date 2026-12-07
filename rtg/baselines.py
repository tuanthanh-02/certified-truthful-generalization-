"""ML baselines for the mechanism comparison (design §8 "Baseline ML").

* k-randomized response (k-RR) over the value space V (Kairouz et al. 2016):
      q(r = v | v) = e^ε / (e^ε + k - 1),  q(r = v' | v) = 1 / (e^ε + k - 1)  (v' ≠ v).
  It is ε-LDP but *not truthful*: it releases wrong values on purpose.  Its
  mechanism-aware posterior has the closed form
      P(v | r=v) = π(v) e^ε / (π(v) e^ε + 1 - π(v)).
* Exponential mechanism over the lattice (McSherry & Talwar 2007) with
  score u(v, r) = -cost(r) on the valid nodes, sensitivity Δu = 1:
      q(r | v) ∝ exp(ε · u(v, r) / (2Δu))  over {r : valid(r, v)}.
  Truthful by construction (support ⊆ valid nodes) but *not* posterior-bounded.
* Samarati-style deterministic minimal generalization (Samarati & Sweeney
  1998): choose a single global level ℓ (uniform across values) — the smallest
  such that every released node has at least k rows in the table — and map
  every value to its ancestor at level ℓ.  (The full-lattice search of
  Samarati is a strict superset; the global-level variant is enough to expose
  the homogeneity problem of Proposition 1.)
* Safest-node (the natural deterministic competitor): route v to its lowest
  ancestor whose *validity* pre-image has max-prior fraction ≤ ρ.  Not
  posterior-bounded in general: the values actually routed to a node can be a
  strict subset of its validity pre-image (Adult occupation, ρ = .805:
  Armed-Forces alone reaches the root, posterior 1; design demo, ρ = .5: .625).
* Optimal deterministic mechanism: the RTG LP with q(r|v) ∈ {0, 1}, solved as a
  MILP (HiGHS).  It is the best truthful deterministic mechanism meeting the
  same posterior bounds, so cost(RTG) ≤ cost(Det-OPT) is Proposition 3's
  refined bound and the difference is the exact price of determinism.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .lattice import Lattice
from .rtg import Mechanism, Predicates, build_lp, deterministic_mechanism, top_mechanism


def krr_mechanism(lattice: Lattice, prior: Dict[str, float], eps: float) -> Mechanism:
    V = lattice.values
    k = len(V)
    p_keep = np.exp(eps) / (np.exp(eps) + k - 1.0)
    p_other = 1.0 / (np.exp(eps) + k - 1.0)
    q = {v: {v2: (p_keep if v2 == v else p_other) for v2 in V} for v in V}
    m = Mechanism(lattice, prior, q, name=f"kRR(eps={eps})")
    m.info = {"eps": eps, "truthful": False}
    return m


def krr_posterior_closed_form(prior: Dict[str, float], eps: float, v: str) -> float:
    """P(v | r = v) under k-RR with prior π."""
    e = np.exp(eps)
    return float(prior[v] * e / (prior[v] * e + (1.0 - prior[v])))


def exponential_mechanism(lattice: Lattice, prior: Dict[str, float], eps: float, sensitivity: float = 1.0) -> Mechanism:
    q: Dict[str, Dict[str, float]] = {}
    for v in lattice.values:
        cands = lattice.valid_nodes(v)
        scores = np.array([-lattice.cost[r] for r in cands])
        w = np.exp(eps * scores / (2.0 * sensitivity))
        w = w / w.sum()
        q[v] = {r: float(p) for r, p in zip(cands, w)}
    m = Mechanism(lattice, prior, q, name=f"ExpMech(eps={eps})")
    m.info = {"eps": eps, "truthful": True}
    return m


def ancestor_at_level(lattice: Lattice, v: str, level: int) -> str:
    chain = lattice.ancestors(v)  # [v, parent, ..., top]
    return chain[min(level, len(chain) - 1)]


def samarati_minimal_generalization(lattice: Lattice, prior: Dict[str, float], column: Sequence[str], k: int) -> Mechanism:
    """Deterministic global-level generalization achieving k-anonymity on ``column``."""
    col = [str(x) for x in column]
    for level in range(lattice.height + 1):
        g = {v: ancestor_at_level(lattice, v, level) for v in lattice.values}
        counts: Dict[str, int] = {}
        for x in col:
            counts[g[x]] = counts.get(g[x], 0) + 1
        if all(c >= k for c in counts.values()):
            m = deterministic_mechanism(lattice, prior, g, name=f"Samarati(k={k},level={level})")
            m.info = {"k": k, "level": level}
            return m
    g = {v: lattice.top for v in lattice.values}
    m = deterministic_mechanism(lattice, prior, g, name=f"Samarati(k={k},level=top)")
    m.info = {"k": k, "level": lattice.height}
    return m


def safest_node_mechanism(lattice: Lattice, prior: Dict[str, float], rho: float) -> Mechanism:
    """Deterministic 'map to the lowest ancestor whose validity pre-image has
    max prior mass fraction ≤ ρ' — the natural deterministic competitor of RTG.
    It ignores homogeneity of sensitive predicates (Proposition 1)."""
    g: Dict[str, str] = {}
    for v in lattice.values:
        chosen = lattice.top
        for r in lattice.ancestors(v):
            pre = lattice.pre_image(r)
            mass = sum(prior[x] for x in pre)
            if mass > 0 and max(prior[x] for x in pre) / mass <= rho + 1e-12:
                chosen = r
                break
        g[v] = chosen
    m = deterministic_mechanism(lattice, prior, g, name=f"SafestNode(rho={rho})")
    return m


def csanitized_mechanism(lattice: Lattice, prior: Dict[str, float], alpha: float) -> Mechanism:
    """C-sanitized (Sanchez & Batet 2015): release a generalization that discloses at most
    ``alpha`` bits about the value it replaces.

    Their model asks that no released term give more than a set amount of information about the
    sensitive entity, measured as pointwise mutual information from corpus statistics.  On a
    generalization lattice that criterion has a closed form.  For a truthful ``r`` -- an ancestor of
    ``v`` -- the posterior is ``P(v | r) = prior[v] / P(r)`` with ``P(r)`` the prior mass of the
    values ``r`` is truthful for, so

        PMI(v; r) = log2( P(v|r) / prior[v] ) = -log2 P(r),

    which does not depend on ``v`` at all: the information a generalization carries is its own
    surprisal.  So the model becomes "release the most specific ancestor whose mass is at least
    2**-alpha", a mass threshold rather than a posterior threshold.

    That difference is the point of including it.  A node can be massive and still be dominated by one
    value, so C-sanitized can meet its own bound while leaving a posterior far above it -- exactly
    where the prior is skewed.  And it is deterministic, so the vulnerability floor theorem says it
    cannot sit at the floor unless it releases nothing but the root.  Neither statement is assumed
    here; experiments/csanitized.py measures both.
    """
    if alpha < -1e-9:
        raise ValueError(f"alpha is a number of bits, got {alpha}")
    alpha = max(alpha, 0.0)      # -log2(1.0) comes back as -0.0, or -3e-16 after rounding
    floor_mass = 2.0 ** (-alpha)
    g: Dict[str, str] = {}
    for v in lattice.values:
        chosen = lattice.top
        for r in lattice.ancestors(v):
            mass = sum(prior[x] for x in lattice.pre_image(r))
            if mass >= floor_mass - 1e-12:
                chosen = r
                break
        g[v] = chosen
    return deterministic_mechanism(lattice, prior, g, name=f"C-sanitized(alpha={alpha:g})")


def worst_posterior(mech: Mechanism) -> float:
    """max over released nodes of the Bayes adversary's best posterior -- the quantity rho bounds."""
    worst = 0.0
    for r in mech.lattice.nodes:
        if mech.release_prob(r) <= 0:
            continue
        post = mech.posterior(r)
        if post:
            worst = max(worst, max(post.values()))
    return worst


def csanitized_thresholds(lattice: Lattice, prior: Dict[str, float]) -> List[float]:
    """Every alpha at which the mechanism can change: the surprisal of each node, coarsest first.

    Sweeping a continuum would be guesswork; the mechanism is a step function of alpha and these are
    its steps, so a sweep over them is exact.
    """
    import math

    out = set()
    for r in lattice.nodes:
        mass = sum(prior[x] for x in lattice.pre_image(r))
        if mass > 0:
            out.add(-math.log2(mass))
    return sorted(out)


def csanitized_for_posterior(lattice: Lattice, prior: Dict[str, float], rho: float):
    """The most specific C-sanitized release that still meets *our* posterior bound.

    C-sanitized is stated with its own threshold, not with rho, so comparing it with RTG at a given
    rho means asking which of its settings satisfy rho and taking the cheapest.  Returns
    ``(mechanism, alpha)``, or ``(None, None)`` if no setting does -- which is itself a result.
    """
    best = None
    for alpha in csanitized_thresholds(lattice, prior):
        m = csanitized_mechanism(lattice, prior, alpha)
        if worst_posterior(m) <= rho + 1e-12:
            if best is None or m.expected_cost() < best[0].expected_cost():
                best = (m, alpha)
    return best if best else (None, None)


def optimal_deterministic_mechanism(lattice: Lattice, prior: Dict[str, float], rho: float,
                                    rho_s: Optional[float] = None,
                                    predicates: Optional[Predicates] = None) -> Mechanism:
    """argmin E[cost] over deterministic truthful g with max P(v|r) ≤ ρ (and
    max P(s|r) ≤ ρ_s): the RTG LP of ``rtg.build_lp`` with binary variables.
    Feasible whenever ρ ≥ max π (route everything to ⊤); falls back to ⊤ otherwise."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    lp = build_lp(lattice, prior, rho, rho_s, predicates)
    cons = [LinearConstraint(lp.A_eq, lp.b_eq, lp.b_eq)]
    if lp.A_ub.shape[0]:
        cons.append(LinearConstraint(lp.A_ub, -np.inf, lp.b_ub))
    res = milp(lp.c, constraints=cons, integrality=np.ones(len(lp.pairs)), bounds=Bounds(0, 1))
    name = f"DetOPT(rho={rho:.3f}" + (f",rho_s={rho_s:.3f})" if rho_s is not None else ")")
    if res.status != 0 or res.x is None:
        m = top_mechanism(lattice, prior, name=name)
        m.status = "infeasible_fallback_top"
        return m
    g = {v: r for k, (v, r) in enumerate(lp.pairs) if res.x[k] > 0.5}
    m = deterministic_mechanism(lattice, prior, g, name=name)
    m.info = {"beta": rho, "beta_s": rho_s, "objective": float(res.fun),
              "check": m.check_constraints(rho, rho_s, predicates, tol=1e-7)}
    return m
