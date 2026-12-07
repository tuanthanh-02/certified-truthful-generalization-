"""The classical syntactic privacy models as MILPs over the same lattice, for Tier A of the paper.

Each of ℓ-diversity, t-closeness and β-likeness is a constraint on a *partition* of the value set, so each
one is the same objective as Det-OPT — minimise E[cost] over a deterministic truthful generalization — with
its own constraint in place of the posterior bound.  Putting them in one builder is what makes the
comparison fair: identical lattice, identical prior, identical objective, identical solver, one constraint
block swapped.

**Why every baseline must be read at the posterior it achieves, never at a shared ρ.**  A deterministic
truthful mechanism ``b`` is a feasible point of the Det-OPT MILP at the threshold ``b`` itself attains,
``p(b) = max_r max_v P(v|r)``.  Hence

    cost(RTG @ p(b)) ≤ cost(Det-OPT @ p(b)) ≤ cost(b)

and only at ``p(b)``.  None of these models bounds ``max P(v|r)``, so at a shared ρ a classical partition
can be *cheaper* than Det-OPT while leaking *more* — ``rtg/tests/test_compare.py`` carries the
counterexample that killed the shared-ρ version of this claim.

**t-closeness reduces to a minimum class mass.**  Li et al. define t-closeness with a distance between the
within-class distribution and the global one; with the variational distance, for a *deterministic* g,

    D(P(·|r), π) = ½ Σ_v |P(v|r) − π(v)|
                 = ½ [ Σ_{v: g(v)=r} π(v) (1 − m_r)/m_r + Σ_{v: g(v)≠r} π(v) ]
                 = ½ [ (1 − m_r) + (1 − m_r) ] = 1 − m_r

where ``m_r = Σ_{g(v)=r} π(v)``.  So t-closeness(t) on a partition is exactly ``m_r ≥ 1 − t`` for every
non-empty class: one sparse row per node, and a statement worth making in the paper because it puts
t-closeness and our bound on the same footing — ours forces the heaviest value's class to carry mass
``≥ π(v*)/ρ``, theirs forces *every* class to carry ``≥ 1 − t``.  Verified exhaustively in
``rtg/tests/test_classical.py``.  This is the variational-distance definition, not the EMD one the paper
prefers for ordered or hierarchical attributes; EMD does **not** collapse this way, and the code says so
rather than quietly reporting one as the other.

References: ℓ-diversity 10.1109/icde.2006.1, t-closeness 10.1109/icde.2007.367856,
β-likeness 10.14778/2350229.2350255.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .lattice import Lattice
from .rtg import LPData, Mechanism, build_lp_sparse, deterministic_mechanism, feasible_thresholds

GAP_TOL = 1e-3

MODELS = ("ldiversity", "tcloseness", "blikeness")
CITATION = {"ldiversity": "10.1109/icde.2006.1",
            "tcloseness": "10.1109/icde.2007.367856",
            "blikeness": "10.14778/2350229.2350255"}
#: ``blikeness`` takes a *multiplicative* ρ — P(v|r) ≤ (1+ρ)π(v) — which is a different quantity from this
#: project's additive posterior bound of the same letter.  The collision is real and unresolved; the code
#: never calls this parameter ``rho`` on its own to avoid making it worse.
PARAM_NAME = {"ldiversity": "l", "tcloseness": "t", "blikeness": "beta_L"}


def build_milp_classical(lattice: Lattice, prior: Dict[str, float], model: str,
                         param: float) -> Tuple[LPData, np.ndarray]:
    """``(lp, integrality)`` for one classical model: same objective as Det-OPT, its constraint instead.

    Variable layout is ``build_lp_sparse``'s — the K valid (v, r) pairs, then one mass variable per node —
    extended with one binary "class r is used" indicator per node for the two models that need it (a model
    that constrains *non-empty* classes must not impose anything on an empty one).
    """
    from scipy.sparse import csr_matrix, hstack, vstack

    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    base = build_lp_sparse(lattice, prior, 1.0)      # ρ = 1 makes the posterior rows vacuous
    R_ = lattice.nodes
    K, N = len(base.pairs), base.n_mass
    assert N == len(R_)
    needs_used = model in ("ldiversity", "tcloseness")
    extra_cols = N if needs_used else 0
    width = K + N + extra_cols
    used = {r: K + N + j for j, r in enumerate(R_)} if needs_used else {}

    c = np.concatenate([base.c, np.zeros(extra_cols)])
    A_eq = hstack([base.A_eq, csr_matrix((base.A_eq.shape[0], extra_cols))], format="csr")

    rows, cols, vals, labels, rhs = [], [], [], [], []

    def row(entries, label, b=0.0):
        i = len(labels)
        for col, val in entries:
            rows.append(i), cols.append(col), vals.append(val)
        labels.append(label), rhs.append(b)

    if needs_used:                                   # x[v, r] ≤ used[r]
        for (v, r) in base.pairs:
            row([(base.index[(v, r)], 1.0), (used[r], -1.0)], f"used[{r}]>=x[{r}|{v}]")

    if model == "ldiversity":                        # at least ``l`` distinct values in a non-empty class
        pre: Dict[str, List[str]] = {r: [] for r in R_}
        for (v, r) in base.pairs:
            pre[r].append(v)
        for r in R_:
            if not pre[r]:
                continue
            row([(used[r], float(param))] + [(base.index[(v, r)], -1.0) for v in pre[r]],
                f"ldiv[{r}]>={param}")
    elif model == "tcloseness":                      # m_r ≥ (1 − t) for every non-empty class
        for j, r in enumerate(R_):
            row([(used[r], 1.0 - float(param)), (K + j, -1.0)], f"tclose[{r}]: m>={1 - param:.4f}")
    else:                                            # β-likeness: P(v|r) ≤ (1+β_L) π(v)  ⟺  x ≤ (1+β_L) m_r
        at = {r: j for j, r in enumerate(R_)}        # a dict, not R_.index: that was O(K·N)
        for (v, r) in base.pairs:
            row([(base.index[(v, r)], 1.0), (K + at[r], -(1.0 + float(param)))],
                f"blike[{r}|{v}]<=(1+{param})pi")

    A_ub = csr_matrix((vals, (rows, cols)), shape=(len(labels), width))
    lp = LPData(base.pairs, base.index, c, A_eq, base.b_eq, A_ub, np.array(rhs, dtype=float),
                labels, n_mass=N + extra_cols)
    integrality = np.zeros(width)
    integrality[:K] = 1                              # the partition
    for j in range(extra_cols):                      # and the "used" indicators
        integrality[K + N + j] = 1
    return lp, integrality


@dataclass
class ClassicalResult:
    model: str
    param: float
    family: str = ""
    status: str = ""
    certified: bool = False
    cost: Optional[float] = None
    bound: Optional[float] = None
    posterior: Optional[float] = None       # the max P(v|r) this baseline actually achieves
    rho_min: Optional[float] = None
    mech: Optional[Mechanism] = None
    seconds: float = 0.0


def solve_classical(lattice: Lattice, prior: Dict[str, float], model: str, param: float, *,
                    family: str = "", time_limit: float = 240.0) -> ClassicalResult:
    """Cheapest deterministic generalization satisfying ``model`` at ``param``, certified where possible."""
    import time

    from scipy.optimize import Bounds, LinearConstraint, milp

    t0 = time.time()
    bmin = feasible_thresholds(prior)["beta_min"]
    lp, integrality = build_milp_classical(lattice, prior, model, param)
    cons = [LinearConstraint(lp.A_eq, lp.b_eq, lp.b_eq)]
    if lp.A_ub.shape[0]:
        cons.append(LinearConstraint(lp.A_ub, -np.inf, lp.b_ub))
    res = milp(lp.c, constraints=cons, integrality=integrality, bounds=Bounds(0, 1),
               options={"time_limit": time_limit})
    bound = getattr(res, "mip_dual_bound", None)
    out = ClassicalResult(model=model, param=param, family=family, rho_min=float(bmin),
                          bound=None if bound is None else float(bound), seconds=time.time() - t0)
    if res.status != 0 or res.x is None:
        out.status = f"no incumbent (status={res.status})"
        return out
    g = {v: r for k, (v, r) in enumerate(lp.pairs) if res.x[k] > 0.5}
    missing = [v for v in lattice.values if v not in g]
    if missing:                                      # should not happen: the stochastic rows are equalities
        out.status = f"incomplete partition, {len(missing)} values unassigned"
        return out
    mech = deterministic_mechanism(lattice, prior, g, name=f"{model}({param})")
    out.mech, out.cost = mech, mech.expected_cost()
    out.posterior = mech.max_value_posterior()
    out.certified = (bound is not None
                     and abs(out.cost - bound) < GAP_TOL * max(1.0, abs(out.cost)))
    out.status = "optimal" if out.certified else "incumbent only"
    return out
