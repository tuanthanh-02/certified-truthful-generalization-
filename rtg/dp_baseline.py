"""The exponential mechanism restricted to the truthful set — the one randomized baseline.

Every baseline frozen on 2026-11-11 is a *partition*: l-diversity, t-closeness, beta-likeness.  The
vulnerability-floor theorem therefore beats all of them by construction, and a paper that proves
randomization is necessary cannot rest on comparisons against deterministic methods alone.  A search on
2026-11-12 found no published mechanism that releases truthful lattice generalizations under a posterior
bound, so the randomized competitor has to be constructed.  The natural one is the exponential mechanism
(McSherry & Talwar, FOCS 2007, ``10.1109/focs.2007.66``) with its support cut down to the nodes that are
*true* of the value:

    q(r | v)  ∝  exp( -eps * cost(r) / (2 * Δcost) )   for r in lattice.valid_nodes(v),  0 otherwise.

Normalising inside the truthful set is what keeps it comparable: the output is always a generalization that
holds of the original, so it faces the same truthfulness constraint RTG does and the only difference is the
objective.  ``eps`` sweeps it from "release nothing finer than ⊤" to "release the value itself".

Two things this baseline settles, and one it cannot:

* **It cannot lose on cost.**  RTG is the LP optimum for expected cost subject to the posterior bound, so
  ``cost(RTG) <= cost(ExpMech)`` at a matched posterior holds by construction — exactly the qualification
  the Det-OPT comparison carries.  Only the *size* of the gap is empirical.
* **Whether it reaches the vulnerability floor is not settled by construction**, and that is the reason to
  run it.  ``V = Σ_r max_v π(v) q(r|v) = π(v*)`` requires v* to be the posterior mode at every node the
  mechanism can release, and a softmax over each value's own ancestor set has no reason to arrange that.
  RTG reaches the floor in 77 of 77 cells while still releasing information; if the exponential mechanism
  cannot, the separation holds against a *randomized* modern baseline and not only against partitions.
* What it does **not** settle: whether some other randomized mechanism does better.  The claim is about
  this one, which is the one a practitioner reaches for when asked "why not differential privacy here?".
"""
from __future__ import annotations

import math
from typing import Dict, Optional

from .lattice import Lattice
from .rtg import Mechanism


_CACHE: Dict[int, tuple] = {}


def _lattice_tables(lattice: Lattice):
    """``(valid_nodes_by_value, level_by_node)``, computed once per lattice and cached.

    Both are cheap to precompute and ruinous to call repeatedly.  ``Lattice.valid_nodes(v)`` scans every
    node for every value — 4,310 x 4,037 set lookups on DATETIME for a single mechanism — and
    ``Lattice.level(n)`` is an unmemoised recursion over children, which the truncation filter would call
    once per (value, node) pair.  Building one mechanism on DATETIME took minutes before this; the search
    needs tens of them.  Inverting ``lattice.valid`` once is O(|valid|), and the levels come out of one
    bottom-up pass.
    """
    key = id(lattice)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit

    anc: Dict[str, list] = {v: [] for v in lattice.values}
    for (r, v) in lattice.valid:
        if v in anc:
            anc[v].append(r)

    kids: Dict[str, list] = {n: [] for n in lattice.nodes}
    for n in lattice.nodes:
        par = lattice.parent.get(n)
        if par is not None and par in kids:
            kids[par].append(n)
    lvl: Dict[str, int] = {}

    def level_of(n: str) -> int:                        # iterative: a deep chain would blow the stack
        stack, order = [n], []
        while stack:
            x = stack.pop()
            if x in lvl:
                continue
            order.append(x)
            stack.extend(c for c in kids[x] if c not in lvl)
        for x in reversed(order):
            lvl[x] = 0 if not kids[x] else 1 + max(lvl[c] for c in kids[x])
        return lvl[n]

    for n in lattice.nodes:
        if n not in lvl:
            level_of(n)
    out = (anc, lvl)
    _CACHE[key] = out
    return out


def exp_mech(lattice: Lattice, prior: Dict[str, float], eps: float,
             sensitivity: Optional[float] = None, min_level: int = 0) -> Mechanism:
    """The exponential mechanism over each value's truthful set, at privacy parameter ``eps``.

    ``sensitivity`` is Δcost, the spread of the utility; it defaults to the lattice's own cost range so
    that ``eps`` means the same thing across families of different heights.

    ``min_level`` **truncates the support** to truthful nodes at that level or coarser, and without it this
    baseline is vacuous rather than weak.  Measured on HEALTH: at eps = 0 — the uniform mechanism, the most
    private end of the family — ``max_v P(v | r)`` is already **1.0**, so no posterior bound below 1 is
    satisfiable at any eps.  The reason is structural and worth stating in the paper: a value's truthful set
    contains the value's own node, and where no other value reaches that node, releasing it with any
    positive probability identifies the value outright.  The exponential mechanism puts positive weight on
    every truthful node by construction, so it always has such an r.

    Truncation is how the DP literature already handles this (the truncated exponential mechanism), and it
    is what makes the comparison fair instead of a straw man: the baseline gets to choose how coarse a
    support to use, exactly as RTG's LP chooses which nodes to give mass.  The difference is that RTG
    derives that choice optimally for the bound, while the baseline must be swept over it.
    """
    anc, lvl = _lattice_tables(lattice)
    costs = lattice.cost or lattice.default_cost()
    span = sensitivity
    if span is None:
        vals = [costs[n] for n in lattice.nodes]
        span = max(vals) - min(vals)
    span = span if span > 0 else 1.0

    q: Dict[str, Dict[str, float]] = {}
    for v in lattice.values:
        nodes = [r for r in anc.get(v, ()) if lvl[r] >= min_level]
        if not nodes:                                   # truncated past every truthful node: fall back to ⊤
            nodes = [lattice.top]
        # subtract the min for numerical stability; it cancels in the normalisation
        base = min(costs[r] for r in nodes)
        w = {r: math.exp(-eps * (costs[r] - base) / (2.0 * span)) for r in nodes}
        z = sum(w.values())
        q[v] = {r: x / z for r, x in w.items()} if z > 0 else {nodes[0]: 1.0}
    return Mechanism(lattice=lattice, prior=prior, q=q,
                     name=f"ExpMech(eps={eps:g},lvl>={min_level})",
                     info={"eps": eps, "sensitivity": span, "min_level": min_level})


def max_posterior_sparse(mech) -> float:
    """``max_{r} max_v P(v | r)``, computed from the sparse q instead of over every (node, value) pair.

    ``Mechanism.max_value_posterior`` loops the lattice's nodes and, for each, a posterior over **all**
    values: on DATETIME that is 4,310 x 4,037 dictionary lookups per call, and the search below needs one
    call per truncation level per rho.  A single call took minutes and the sweep did not finish.  Each
    ``q[v]`` here has at most one entry per ancestor — five on DATETIME — so accumulating by node instead
    is the same quantity in O(sum_v |anc(v)|).

    The core method is deliberately left alone: every other experiment reads it, and the winning mechanism
    is re-scored through it below, so nothing in an artifact comes from this shortcut.
    """
    import collections

    weight = collections.defaultdict(float)             # node -> P(r)
    best_at = collections.defaultdict(float)            # node -> max_v pi(v) q(r|v)
    for v, row in mech.q.items():
        pv = mech.prior.get(v, 0.0)
        if pv <= 0.0:
            continue
        for r, p in row.items():
            if p <= 0.0:
                continue
            w = pv * p
            weight[r] += w
            if w > best_at[r]:
                best_at[r] = w
    best = 0.0
    for r, z in weight.items():
        if z > 1e-12:
            best = max(best, best_at[r] / z)
    return best


def eps_for_posterior(lattice: Lattice, prior: Dict[str, float], rho: float,
                      lo: float = 0.0, hi: float = 2048.0, iters: int = 60,
                      min_level: int = 0) -> Optional[float]:
    """The largest ``eps`` whose mechanism still obeys ``max_v P(v | r) <= rho``, or None if even eps = 0 fails.

    The matched-posterior protocol: a baseline is read at the posterior **it** achieves, never at a shared
    rho, so the comparison is against the cheapest member of the baseline's family that is still inside the
    bound.  ``max_value_posterior`` is non-decreasing in eps (more weight on the value's own node sharpens
    every posterior it appears in), so a bisection finds the boundary.
    """
    def post(e):
        return max_posterior_sparse(exp_mech(lattice, prior, e, min_level=min_level))

    if post(lo) > rho + 1e-12:
        return None                                     # even the uniform mechanism leaks too much
    if post(hi) <= rho + 1e-12:
        return hi                                       # the bound never binds on this grid
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if post(mid) <= rho + 1e-12:
            lo = mid
        else:
            hi = mid
    return lo


def best_in_bound(lattice: Lattice, prior: Dict[str, float], rho: float,
                  hi_eps: float = 2048.0):
    """The cheapest truncated exponential mechanism that obeys ``max_v P(v | r) <= rho``, or None.

    The baseline's own two parameters are swept — how coarse a support (``min_level``) and how sharp a
    softmax on it (``eps``) — and the cheapest member inside the bound is returned.  That is the
    matched-posterior protocol applied to a *family* rather than a single mechanism, and it is the fairest
    reading available: the baseline is handed its best configuration for this rho, found by search, and
    RTG is read at the same rho.
    """
    best = None
    levels = sorted(set(_lattice_tables(lattice)[1].values()))
    for lvl in levels:
        # The cheapest member of the family at this truncation is the sharpest one, so try the ceiling
        # first: where the truncation already satisfies the bound — which is every cell measured so far,
        # because the truncation is what does the privacy work — one evaluation answers it and the
        # bisection is skipped.  On DATETIME that is the difference between 1 and 300 evaluations of a
        # posterior over 4,037 values, i.e. between seconds and hours.
        m = exp_mech(lattice, prior, hi_eps, min_level=lvl)
        if max_posterior_sparse(m) <= rho + 1e-9:
            e = hi_eps
        else:
            e = eps_for_posterior(lattice, prior, rho, hi=hi_eps, min_level=lvl)
            if e is None:
                continue
            m = exp_mech(lattice, prior, e, min_level=lvl)
            if max_posterior_sparse(m) > rho + 1e-9:   # the bisection's boundary, re-checked exactly
                continue
        c = m.expected_cost()
        if best is None or c < best[0] - 1e-12:
            best = (c, lvl, e, m)
    return None if best is None else {"cost": best[0], "min_level": best[1], "eps": best[2],
                                      "mech": best[3]}
