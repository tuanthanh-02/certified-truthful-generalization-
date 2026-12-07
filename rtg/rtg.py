"""Randomized Truthful Generalization — the linear program of design §4.2.

Problem (for one attribute family with value space V, lattice nodes R,
prior π, cost, sensitive predicates S):

    minimise   Σ_v π(v) Σ_r q(r|v) · cost(r)
    subject to Σ_r q(r|v) = 1                                   ∀ v          (row-stochastic)
               q(r|v) ≥ 0,  q(r|v) = 0 unless valid(r, v)       ∀ r, v       (truthful)
               π(v) q(r|v) ≤ ρ · Σ_{v'} π(v') q(r|v')           ∀ r, v       (value posterior ≤ ρ)
               Σ_{v: s(v)=1} π(v) q(r|v) ≤ ρ_s · Σ_{v'} π(v') q(r|v')  ∀ r, s  (predicate posterior ≤ ρ_s)

The two posterior constraints are the linearised forms of P(v | r) ≤ ρ and
P(s | r) ≤ ρ_s (multiply both sides by P(r) = Σ_{v'} π(v') q(r|v') ≥ 0).  They
are vacuous for nodes that receive no mass, which is exactly what we want.

Variable indexing
-----------------
Only the valid (v, r) pairs are variables.  ``pairs[k] = (v, r)`` and
``index[(v, r)] = k``; K = len(pairs).  Matrices are built explicitly in
``build_lp`` so that they can be inspected in tests and in the paper appendix.

    c[k]                      = π(v) cost(r)
    A_eq[i, k]                = 1 if pairs[k][0] == values[i]               (|V| rows)
    A_ub (value rows)         for each valid (v, r):  (1-ρ) π(v) at k=(v,r),  -ρ π(v') at k=(v',r)  (K rows)
    A_ub (predicate rows)     for each r, s:          π(v)(s(v) - ρ_s) at k=(v, r)                  (|R|·|S| rows)
    b_eq = 1, b_ub = 0, bounds 0 ≤ x ≤ 1.

Row scaling.  Each value row is divided by π(v) and each predicate row by the
smallest positive π(v) among r's valid values, so that a slack of the solver's
feasibility tolerance (~1e-7) is a slack in posterior units, not in joint mass.
Unscaled, a value with π(v) = 2e-5 (Adult: Holand-Netherlands, 1 row in 45 222)
can be released as itself with posterior 1 > ρ inside the tolerance.

Feasibility (design Proposition 3): routing every v to ⊤ is feasible iff
ρ ≥ max_v π(v) and ρ_s ≥ P_π(s) for every s.  When the LP is infeasible we fall
back to that ⊤-mechanism and report it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from .lattice import Lattice

Predicates = Dict[str, Dict[str, int]]  # name -> {value: 0/1}


# =============================================================================
# Mechanism
# =============================================================================
@dataclass
class Mechanism:
    """A (possibly randomized) release mechanism q(r | v) on a lattice."""

    lattice: Lattice
    prior: Dict[str, float]
    q: Dict[str, Dict[str, float]]  # q[v][r]
    name: str = "mechanism"
    status: str = "ok"
    info: Dict = field(default_factory=dict)

    # ---------------------------------------------------------------- sampling
    def sample(self, v: str, rng: np.random.Generator) -> str:
        rs = list(self.q[v].keys())
        ps = np.array([self.q[v][r] for r in rs], dtype=float)
        ps = np.clip(ps, 0, None)
        ps = ps / ps.sum()
        return rs[int(rng.choice(len(rs), p=ps))]

    def release_prob(self, r: str) -> float:
        """P(r) = Σ_v π(v) q(r|v)."""
        return float(sum(self.prior[v] * self.q[v].get(r, 0.0) for v in self.lattice.values))

    def joint(self, v: str, r: str) -> float:
        return float(self.prior[v] * self.q[v].get(r, 0.0))

    # --------------------------------------------------------------- posterior
    def posterior(self, r: str) -> Dict[str, float]:
        """Exact posterior of a Bayes adversary who knows q and π."""
        pr = self.release_prob(r)
        if pr <= 0:
            return {v: 0.0 for v in self.lattice.values}
        return {v: self.joint(v, r) / pr for v in self.lattice.values}

    def predicate_posterior(self, r: str, s: Dict[str, int]) -> float:
        pr = self.release_prob(r)
        if pr <= 0:
            return 0.0
        return float(sum(self.joint(v, r) for v in self.lattice.values if s.get(v, 0) == 1) / pr)

    def max_value_posterior(self) -> float:
        """max_{r: P(r)>0} max_v P(v|r)."""
        best = 0.0
        for r in self.lattice.nodes:
            if self.release_prob(r) > 1e-12:
                best = max(best, max(self.posterior(r).values()))
        return best

    def max_predicate_posterior(self, s: Dict[str, int]) -> float:
        best = 0.0
        for r in self.lattice.nodes:
            if self.release_prob(r) > 1e-12:
                best = max(best, self.predicate_posterior(r, s))
        return best

    def bayes_vulnerability(self) -> float:
        """Σ_r max_v π(v) q(r|v)  — success prob. of the Bayes-optimal guesser."""
        return float(sum(max(self.joint(v, r) for v in self.lattice.values) for r in self.lattice.nodes))

    def predicate_vulnerability(self, s: Dict[str, int]) -> float:
        """Σ_r max(P(r, s=1), P(r, s=0)) — success prob. of guessing the predicate."""
        tot = 0.0
        for r in self.lattice.nodes:
            p1 = sum(self.joint(v, r) for v in self.lattice.values if s.get(v, 0) == 1)
            p0 = self.release_prob(r) - p1
            tot += max(p0, p1)
        return float(tot)

    # ----------------------------------------------------------------- utility
    def expected_cost(self) -> float:
        return float(
            sum(self.prior[v] * self.q[v].get(r, 0.0) * self.lattice.cost[r]
                for v in self.lattice.values for r in self.q[v])
        )

    def support(self, tol: float = 1e-9) -> List[Tuple[str, str]]:
        """(v, r) pairs with q(r|v) > tol — Theorem 2 sparsity report."""
        return [(v, r) for v in self.lattice.values for r, p in self.q[v].items() if p > tol]

    # ------------------------------------------------------------------ checks
    def is_truthful(self, tol: float = 1e-9) -> bool:
        return all(
            self.lattice.is_valid(r, v)
            for v in self.lattice.values for r, p in self.q[v].items() if p > tol
        )

    def check_constraints(
        self,
        rho: float,
        rho_s: Optional[float] = None,
        predicates: Optional[Predicates] = None,
        tol: float = 1e-7,
    ) -> Dict[str, float]:
        """Return the worst violation of each constraint family (≤ tol means OK)."""
        out: Dict[str, float] = {}
        out["row_sum"] = max(abs(sum(self.q[v].values()) - 1.0) for v in self.lattice.values)
        out["nonneg"] = max(0.0, -min(p for v in self.lattice.values for p in self.q[v].values()))
        out["truthful"] = 0.0 if self.is_truthful(tol) else 1.0
        worst = 0.0
        for r in self.lattice.nodes:
            pr = self.release_prob(r)
            for v in self.lattice.values:
                worst = max(worst, self.joint(v, r) - rho * pr)
        out["value_posterior"] = worst
        if predicates and rho_s is not None:
            worst = 0.0
            for r in self.lattice.nodes:
                pr = self.release_prob(r)
                for s in predicates.values():
                    mass = sum(self.joint(v, r) for v in self.lattice.values if s.get(v, 0) == 1)
                    worst = max(worst, mass - rho_s * pr)
            out["predicate_posterior"] = worst
        out["ok"] = float(all(val <= tol for k, val in out.items() if k != "ok"))
        return out

    def as_matrix(self) -> np.ndarray:
        """|V| × |R| matrix Q[i, j] = q(nodes[j] | values[i])."""
        V, R = self.lattice.values, self.lattice.nodes
        Q = np.zeros((len(V), len(R)))
        for i, v in enumerate(V):
            for j, r in enumerate(R):
                Q[i, j] = self.q[v].get(r, 0.0)
        return Q


# =============================================================================
# LP construction / solution
# =============================================================================
@dataclass
class LPData:
    pairs: List[Tuple[str, str]]
    index: Dict[Tuple[str, str], int]
    c: np.ndarray
    A_eq: np.ndarray
    b_eq: np.ndarray
    A_ub: np.ndarray
    b_ub: np.ndarray
    row_labels: List[str]
    n_mass: int = 0          # trailing mass variables m_r of the sparse build (0 for the dense one)


def build_lp(
    lattice: Lattice,
    prior: Dict[str, float],
    rho: float,
    rho_s: Optional[float] = None,
    predicates: Optional[Predicates] = None,
) -> LPData:
    """Build (c, A_eq, b_eq, A_ub, b_ub) with the indexing documented above."""
    V = lattice.values
    R = lattice.nodes
    pairs = [(v, r) for v in V for r in R if lattice.is_valid(r, v)]
    index = {p: k for k, p in enumerate(pairs)}
    K = len(pairs)

    c = np.array([prior[v] * lattice.cost[r] for (v, r) in pairs], dtype=float)

    A_eq = np.zeros((len(V), K))
    for i, v in enumerate(V):
        for r in R:
            if (v, r) in index:
                A_eq[i, index[(v, r)]] = 1.0
    b_eq = np.ones(len(V))

    rows: List[np.ndarray] = []
    labels: List[str] = []
    # value-posterior rows: one per valid (v, r)
    for (v, r) in pairs:
        row = np.zeros(K)
        for v2 in V:
            if (v2, r) in index:
                k = index[(v2, r)]
                row[k] = (1.0 - rho) * prior[v2] if v2 == v else -rho * prior[v2]
        if prior[v] > 0:
            row /= prior[v]
        rows.append(row)
        labels.append(f"post[{r}|{v}]<=rho")
    # predicate rows: one per (r, s)
    if predicates and rho_s is not None:
        for sname, s in predicates.items():
            for r in R:
                row = np.zeros(K)
                any_var = False
                for v in V:
                    if (v, r) in index:
                        row[index[(v, r)]] = prior[v] * (float(s.get(v, 0)) - rho_s)
                        any_var = True
                if any_var:
                    pos = [prior[v] for v in V if (v, r) in index and prior[v] > 0]
                    if pos:
                        row /= min(pos)
                    rows.append(row)
                    labels.append(f"pred[{sname}|{r}]<=rho_s")
    A_ub = np.vstack(rows) if rows else np.zeros((0, K))
    b_ub = np.zeros(A_ub.shape[0])
    return LPData(pairs, index, c, A_eq, b_eq, A_ub, b_ub, labels)


def build_lp_sparse(
    lattice: Lattice,
    prior: Dict[str, float],
    rho: float,
    rho_s: Optional[float] = None,
    predicates: Optional[Predicates] = None,
) -> LPData:
    """The same LP with one extra variable per node, m_r = Σ_u π(u) q(r|u).

    The dense value row for (v, r) carries a coefficient for every value in the preimage of r, so the matrix
    holds Σ_r |preimage(r)|² nonzeros — of the order |V|² for a shallow lattice, which is 22 million for the
    R1 DATE family (|V| = 4 436).  Substituting m_r leaves two per row:

        π(v) q(r|v) − ρ m_r ≤ 0                 (one per valid (v, r), divided by π(v) as in build_lp)
        m_r − Σ_u π(u) q(r|u) = 0               (one per node, |preimage(r)| + 1 nonzeros)

    The feasible set in q is unchanged, so the optimum and the objective are the same; only the matrix is
    smaller.  Variables are the K pairs of ``pairs`` first, then the ``n_mass`` nodes in ``lattice.nodes``
    order, which is what ``solve_rtg`` slices off.
    """
    from scipy.sparse import csr_matrix

    V, R_ = lattice.values, lattice.nodes
    pairs = [(v, r) for v in V for r in R_ if lattice.is_valid(r, v)]
    index = {pair: k for k, pair in enumerate(pairs)}
    K, N = len(pairs), len(R_)
    mass = {r: K + j for j, r in enumerate(R_)}
    preimage: Dict[str, List[str]] = {r: [] for r in R_}
    for (v, r) in pairs:
        preimage[r].append(v)

    c = np.concatenate([np.array([prior[v] * lattice.cost[r] for (v, r) in pairs], dtype=float), np.zeros(N)])

    # equalities: the stochastic rows, then the definition of each m_r
    rows, cols, vals = [], [], []
    for i, v in enumerate(V):
        for r in R_:
            if (v, r) in index:
                rows.append(i), cols.append(index[(v, r)]), vals.append(1.0)
    for j, r in enumerate(R_):
        i = len(V) + j
        rows.append(i), cols.append(mass[r]), vals.append(1.0)
        for v in preimage[r]:
            rows.append(i), cols.append(index[(v, r)]), vals.append(-prior[v])
    A_eq = csr_matrix((vals, (rows, cols)), shape=(len(V) + N, K + N))
    b_eq = np.concatenate([np.ones(len(V)), np.zeros(N)])

    rows, cols, vals, labels = [], [], [], []
    for (v, r) in pairs:                                     # value-posterior rows, two coefficients each
        i = len(labels)
        scale = prior[v] if prior[v] > 0 else 1.0
        rows.append(i), cols.append(index[(v, r)]), vals.append(prior[v] / scale)
        rows.append(i), cols.append(mass[r]), vals.append(-rho / scale)
        labels.append(f"post[{r}|{v}]<=rho")
    if predicates and rho_s is not None:
        for sname, s in predicates.items():
            for r in R_:
                if not preimage[r]:
                    continue
                pos = [prior[v] for v in preimage[r] if prior[v] > 0]
                scale = min(pos) if pos else 1.0
                i = len(labels)
                for v in preimage[r]:
                    rows.append(i), cols.append(index[(v, r)])
                    vals.append(prior[v] * (float(s.get(v, 0)) - rho_s) / scale)
                labels.append(f"pred[{sname}|{r}]<=rho_s")
    A_ub = csr_matrix((vals, (rows, cols)), shape=(len(labels), K + N))
    return LPData(pairs, index, c, A_eq, b_eq, A_ub, np.zeros(len(labels)), labels, n_mass=N)


def build_lp_vuln(
    lattice: Lattice,
    prior: Dict[str, float],
    rho: float,
    vuln_cap: float,
    rho_s: Optional[float] = None,
    predicates: Optional[Predicates] = None,
) -> LPData:
    """``build_lp_sparse`` plus a cap on the Bayes vulnerability V = Σ_r max_v π(v) q(r|v).

    Why this constraint exists at all.  The guarantee max P(v|r) ≤ ρ bounds the adversary's *worst-case*
    posterior and says nothing about the average, so a mechanism may honour ρ while making a Bayes guesser
    more often right.  RTG does exactly that: over the two sweeps it loses to Det-OPT on vulnerability in
    46 of 82 certified cells, because it spends the slack ρ leaves.  That is a defect of the objective, not
    of randomization, and it is fixable in the LP, which is the point of this build.

    The max is what makes it look nonlinear, and one auxiliary variable per node removes that:

        π(v) q(r|v) − w_r ≤ 0                   (one per valid (v, r))
        Σ_r w_r ≤ vuln_cap                      (one row)

    At the optimum each w_r is pushed down to max_v π(v) q(r|v), so Σ_r w_r is V exactly; above the
    optimum it is an over-estimate, which keeps the constraint on the safe side.  The variable block order
    is the K pairs, then the N mass variables m_r of the sparse build, then the N vulnerability variables
    w_r, and ``n_mass`` counts both trailing blocks so ``solve_rtg`` bounds them all.

    Det-OPT has no analogue.  For a deterministic g the vulnerability is pinned by the partition,
    V = Σ_r max_{v ∈ g⁻¹(r)} π(v), with nothing to trade: the class holds isolated points where RTG holds
    a frontier, so "can a deterministic mechanism reach this (cost, V) pair at all" is a feasibility
    question rather than an integrality gap.
    """
    from scipy.sparse import csr_matrix, hstack, vstack

    base = build_lp_sparse(lattice, prior, rho, rho_s, predicates)
    R_ = lattice.nodes
    K, N = len(base.pairs), base.n_mass
    assert N == len(R_), "the sparse build should carry one mass variable per node"

    c = np.concatenate([base.c, np.zeros(N)])
    A_eq = hstack([base.A_eq, csr_matrix((base.A_eq.shape[0], N))], format="csr")

    vuln = {r: K + N + j for j, r in enumerate(R_)}
    rows, cols, vals, labels = [], [], [], []
    for (v, r) in base.pairs:                      # π(v) q(r|v) ≤ w_r, unscaled: both coefficients ≤ 1
        i = len(labels)
        rows.append(i), cols.append(base.index[(v, r)]), vals.append(prior[v])
        rows.append(i), cols.append(vuln[r]), vals.append(-1.0)
        labels.append(f"vuln[{r}|{v}]<=w")
    i = len(labels)
    for r in R_:
        rows.append(i), cols.append(vuln[r]), vals.append(1.0)
    labels.append("sum_w<=vuln_cap")
    extra = csr_matrix((vals, (rows, cols)), shape=(len(labels), K + 2 * N))
    b_extra = np.concatenate([np.zeros(len(labels) - 1), [float(vuln_cap)]])

    old_ub = hstack([base.A_ub, csr_matrix((base.A_ub.shape[0], N))], format="csr")
    A_ub = vstack([old_ub, extra], format="csr")
    b_ub = np.concatenate([base.b_ub, b_extra])
    return LPData(base.pairs, base.index, c, A_eq, b_eq=base.b_eq, A_ub=A_ub, b_ub=b_ub,
                  row_labels=base.row_labels + labels, n_mass=2 * N)


SPARSE_FROM = 2_000      # pairs; above this the dense matrix costs more memory than it saves time


def _kernel_row(kernel: Dict, r: str, v: str) -> Dict[str, float]:
    """B(· | r, v): the pair's own row, else the identity-split one, else the pooled one, else no back-off."""
    return kernel.get((r, v)) or kernel.get((r, r == v)) or kernel.get(r) or {r: 1.0}


def released_channel(q: Dict[str, Dict[str, float]], kernel: Dict) -> Dict[str, Dict[str, float]]:
    """q̃(r' | v) = Σ_r q(r | v) B(r' | r, r = v): what the text shows when a gate backs nodes off."""
    out: Dict[str, Dict[str, float]] = {}
    for v, row in q.items():
        acc: Dict[str, float] = {}
        for r, p in row.items():
            for r2, b in _kernel_row(kernel, r, v).items():
                acc[r2] = acc.get(r2, 0.0) + p * b
        out[v] = acc
    return out


def build_lp_gated(
    lattice: Lattice,
    prior: Dict[str, float],
    rho: float,
    kernel: Dict,
    rho_s: Optional[float] = None,
    predicates: Optional[Predicates] = None,
) -> LPData:
    """The RTG LP over the **released** node, for a renderer whose truthful gate backs nodes off.

    The renderer samples r from q but releases r' = G(r): a node the NLI gate refuses walks up to its
    parent.  If the refusals were independent of the value this would only cost utility, but they are not
    — "Turkey" is entailed for Turkey and refused for a Turkish city — so the released channel is

        t(v, r') = q̃(r' | v) = Σ_r q(r | v) B(r' | r, r = v)

    and the posterior bound has to hold on t, not on q.  On build at ρ = 0.5 the designed channel satisfied
    it everywhere while the released one did not: LOC ``country:TUR`` realised 0.67, ``country:POL`` 0.68.
    B is a fixed kernel estimated from an earlier render (``rtg.text.channel.backoff_kernel``), so t is
    linear in q and this is still an LP.  The objective is the expected cost of the released node, which is
    the utility the text actually delivers: sampling a node the gate will refuse is charged for where it ends.

    Variables: the K pairs (v, r) of q, the same K pairs of t, then one released mass per node.
    """
    from scipy.sparse import csr_matrix

    V, R_ = lattice.values, lattice.nodes
    pairs = [(v, r) for v in V for r in R_ if lattice.is_valid(r, v)]
    index = {pair: k for k, pair in enumerate(pairs)}
    K, N = len(pairs), len(R_)
    tix = {pair: K + k for k, pair in enumerate(pairs)}
    mass = {r: 2 * K + j for j, r in enumerate(R_)}
    preimage: Dict[str, List[str]] = {r: [] for r in R_}
    for (v, r) in pairs:
        preimage[r].append(v)

    c = np.zeros(2 * K + N)
    for (v, r) in pairs:
        c[tix[(v, r)]] = prior[v] * lattice.cost[r]

    contrib: Dict[Tuple[str, str], List[Tuple[int, float]]] = {pair: [] for pair in pairs}
    for (v, r) in pairs:
        for r2, b in _kernel_row(kernel, r, v).items():
            if b > 0 and (v, r2) in index:          # validity is monotone, so an ancestor is valid too
                contrib[(v, r2)].append((index[(v, r)], b))

    rows, cols, vals = [], [], []
    i = 0
    for v in V:                                              # Σ_r q(r|v) = 1
        for r in R_:
            if (v, r) in index:
                rows.append(i), cols.append(index[(v, r)]), vals.append(1.0)
        i += 1
    for pair in pairs:                                       # t(v, r') = Σ_r q(r|v) B(r'|r)
        rows.append(i), cols.append(tix[pair]), vals.append(1.0)
        for k, b in contrib[pair]:
            rows.append(i), cols.append(k), vals.append(-b)
        i += 1
    for r in R_:                                             # m(r') = Σ_u π(u) t(u, r')
        rows.append(i), cols.append(mass[r]), vals.append(1.0)
        for v in preimage[r]:
            rows.append(i), cols.append(tix[(v, r)]), vals.append(-prior[v])
        i += 1
    A_eq = csr_matrix((vals, (rows, cols)), shape=(i, 2 * K + N))
    b_eq = np.concatenate([np.ones(len(V)), np.zeros(K + N)])

    rows, cols, vals, labels = [], [], [], []
    for (v, r) in pairs:                                     # released-posterior rows
        j = len(labels)
        scale = prior[v] if prior[v] > 0 else 1.0
        rows.append(j), cols.append(tix[(v, r)]), vals.append(prior[v] / scale)
        rows.append(j), cols.append(mass[r]), vals.append(-rho / scale)
        labels.append(f"post_released[{r}|{v}]<=rho")
    if predicates and rho_s is not None:
        for sname, s_ in predicates.items():
            for r in R_:
                if not preimage[r]:
                    continue
                pos = [prior[v] for v in preimage[r] if prior[v] > 0]
                scale = min(pos) if pos else 1.0
                j = len(labels)
                for v in preimage[r]:
                    rows.append(j), cols.append(tix[(v, r)])
                    vals.append(prior[v] * (float(s_.get(v, 0)) - rho_s) / scale)
                labels.append(f"pred_released[{sname}|{r}]<=rho_s")
    A_ub = csr_matrix((vals, (rows, cols)), shape=(len(labels), 2 * K + N))
    # n_mass counts every non-q variable, so solve_rtg's bounds and its q = x[:K] slice stay right
    return LPData(pairs, index, c, A_eq, b_eq, A_ub, np.zeros(len(labels)), labels, n_mass=K + N)


def top_mechanism(lattice: Lattice, prior: Dict[str, float], name: str = "top") -> Mechanism:
    """Route every value to ⊤ (full suppression)."""
    q = {v: {lattice.top: 1.0} for v in lattice.values}
    return Mechanism(lattice, prior, q, name=name, status="ok")


def feasible_thresholds(
    prior: Dict[str, float], predicates: Optional[Predicates] = None
) -> Dict[str, float]:
    """The feasibility floors of Proposition 3: ρ ≥ max_v π(v), ρ_s ≥ P_π(s).

    ``rho_min`` is the boundary of the feasible range: at ρ = max π the
    ⊤-mechanism is the only point guaranteed to be feasible, so the LP
    typically degenerates to full suppression there (occupation prior:
    ρ = 0.30 ⇒ E[cost] = cost(⊤)).  A ρ grid for the posterior–cost frontier
    should therefore live on [rho_min, 1] with that endpoint marked; the
    solved mechanism reports the realised case in ``info["degenerate_top"]``.
    """
    out = {"beta_min": float(max(prior.values()))}
    for name, s in (predicates or {}).items():
        out[f"rho_s_min[{name}]"] = float(sum(p for v, p in prior.items() if s.get(v, 0) == 1))
    return out


def feasible_rho_grid(grid: Sequence[float], prior: Dict[str, float]) -> List[float]:
    """{ρ ∈ grid : ρ ≥ max π} — the part of a ρ grid Proposition 3 allows."""
    bmin = max(prior.values())
    return [float(b) for b in grid if b >= bmin - 1e-12]


def solve_rtg(
    lattice: Lattice,
    prior: Dict[str, float],
    rho: float,
    rho_s: Optional[float] = None,
    predicates: Optional[Predicates] = None,
    clean_tol: float = 1e-9,
    sparse: Optional[bool] = None,
    kernel: Optional[Dict] = None,
    vuln_cap: Optional[float] = None,
) -> Mechanism:
    """Solve the RTG LP with HiGHS; return a Mechanism (fallback to ⊤ if infeasible).

    ``sparse`` picks the matrix build: None uses ``build_lp_sparse`` from ``SPARSE_FROM`` pairs upwards.
    ``kernel`` (a gate back-off kernel, see ``build_lp_gated``) puts the bounds on the released node; the
    returned q is still the *sampling* distribution the renderer draws from, and ``info["check"]`` is then
    the check of the released channel, the one the bound is about.

    The returned ``info`` carries the LP status, objective, support size and
    the post-hoc constraint check so that experiments can log them.
    """
    if abs(sum(prior.values()) - 1.0) > 1e-9:
        raise ValueError("prior must sum to 1")
    n_pairs = sum(1 for v in lattice.values for r in lattice.nodes if lattice.is_valid(r, v))
    use_sparse = n_pairs >= SPARSE_FROM if sparse is None else sparse
    if vuln_cap is not None:
        if kernel is not None:
            raise ValueError("vuln_cap and kernel are not implemented together")
        lp = build_lp_vuln(lattice, prior, rho, vuln_cap, rho_s, predicates)
        use_sparse = True
    elif kernel is not None:
        lp = build_lp_gated(lattice, prior, rho, kernel, rho_s, predicates)
        use_sparse = True
    else:
        lp = (build_lp_sparse if use_sparse else build_lp)(lattice, prior, rho, rho_s, predicates)
    res = linprog(
        c=lp.c,
        A_ub=lp.A_ub if lp.A_ub.shape[0] else None,
        b_ub=lp.b_ub if lp.A_ub.shape[0] else None,
        A_eq=lp.A_eq,
        b_eq=lp.b_eq,
        bounds=[(0.0, 1.0)] * (len(lp.pairs) + lp.n_mass),
        method="highs",
    )
    if res.status != 0:
        m = top_mechanism(lattice, prior, name="rtg_fallback_top")
        m.status = "infeasible_fallback_top"
        m.info = {"lp_status": int(res.status), "lp_message": res.message,
                  "feasible_top": rho >= max(prior.values()) - 1e-12,
                  "beta_min": float(max(prior.values())), "degenerate_top": True}
        return m

    x = np.clip(res.x, 0.0, None)
    q: Dict[str, Dict[str, float]] = {v: {} for v in lattice.values}
    for k, (v, r) in enumerate(lp.pairs):
        if x[k] > clean_tol:
            q[v][r] = float(x[k])
    # renormalise rows (removes solver noise ~1e-10)
    for v in lattice.values:
        s = sum(q[v].values())
        if s <= 0:  # should not happen; keep most specific valid node
            q[v] = {lattice.most_specific_valid(v): 1.0}
        else:
            q[v] = {r: p / s for r, p in q[v].items()}
    m = Mechanism(lattice, prior, q, name="rtg", status="ok")
    if kernel is not None:
        # The ghost-mass repair reads posteriors off q; with a gate the bound is on q̃, so check that instead.
        ghosts = []
        released = Mechanism(lattice, prior, released_channel(q, kernel), name="rtg_released")
        check = released.check_constraints(rho, rho_s, predicates, tol=1e-7)
    else:
        ghosts = _move_ghost_mass_to_top(m, rho, rho_s, predicates)
        check = None
    m.info = {
        "lp_status": 0,
        "ghost_nodes_moved": ghosts,
        "objective": float(res.fun),
        "n_vars": len(lp.pairs),
        "n_mass_vars": lp.n_mass,
        "sparse_lp": bool(use_sparse),
        "n_ub_rows": int(lp.A_ub.shape[0]),
        "nnz": int(lp.A_ub.nnz + lp.A_eq.nnz) if use_sparse else int(np.count_nonzero(lp.A_ub)
                                                                     + np.count_nonzero(lp.A_eq)),
        "support_size": len(m.support()),
        "beta": rho,
        "beta_s": rho_s,
        "beta_min": float(max(prior.values())),
        "vuln_cap": vuln_cap,
        "degenerate_top": all(m.q[v].get(lattice.top, 0.0) > 1.0 - 1e-9 for v in lattice.values),
        "check": check if check is not None else m.check_constraints(rho, rho_s, predicates, tol=1e-7),
        "gated": kernel is not None,
    }
    return m


def _move_ghost_mass_to_top(m: Mechanism, rho: float, rho_s: Optional[float],
                            predicates: Optional[Predicates], max_mass: float = 1e-6) -> List[str]:
    """Posterior bounds are homogeneous in q, so any mass on a node whose other
    values carry none gives posterior 1, however small.  The solver's feasibility
    tolerance can leave such "ghost" mass (~1e-8; Adult occupation at
    ρ = ρ_min + 1e-9).  Move the mass of every node that violates a bound while
    P(r) < ``max_mass`` to ⊤ (valid for every v; P(v|⊤) moves by < max_mass)."""
    lat = m.lattice
    moved = []
    for r in lat.nodes:
        if r == lat.top:
            continue
        pr = m.release_prob(r)
        if pr <= 0 or pr >= max_mass:
            continue
        bad = max(m.posterior(r).values()) > rho + 1e-9
        if predicates and rho_s is not None:
            bad = bad or any(m.predicate_posterior(r, s) > rho_s + 1e-9 for s in predicates.values())
        if bad:
            for v in lat.values:
                p = m.q[v].pop(r, 0.0)
                if p > 0:
                    m.q[v][lat.top] = m.q[v].get(lat.top, 0.0) + p
            moved.append(r)
    return moved


# =============================================================================
# Deterministic mechanisms and the randomization gap (Proposition 1)
# =============================================================================
def deterministic_mechanism(
    lattice: Lattice, prior: Dict[str, float], g: Dict[str, str], name: str = "deterministic"
) -> Mechanism:
    """q(r|v) = 1[g(v) = r].  Raises if g is not truthful."""
    for v, r in g.items():
        if not lattice.is_valid(r, v):
            raise ValueError(f"g({v}) = {r} is not a valid generalization")
    q = {v: {g[v]: 1.0} for v in lattice.values}
    return Mechanism(lattice, prior, q, name=name)


def most_specific_mechanism(lattice: Lattice, prior: Dict[str, float]) -> Mechanism:
    return deterministic_mechanism(lattice, prior, {v: lattice.most_specific_valid(v) for v in lattice.values},
                                   name="identity")


def randomization_gap(det: Mechanism, rtg: Mechanism, predicate: Optional[Dict[str, int]] = None) -> Dict[str, float]:
    """Numerics for Proposition 1: how much a mechanism-aware Bayes adversary
    gains on the deterministic mechanism versus the randomized one.

    Returns Bayes vulnerability of each, their difference, and (optionally)
    the same for the sensitive predicate, plus the max posterior on the
    predicate (which equals 1 under a homogeneous pre-image).

    This compares two *mechanisms* under one (exact Bayes) adversary.  It is
    **not** the Mechanism-Aware Gap of design §2.4, which compares two
    *adversary levels* on one mechanism — that one is
    ``adversary.mechanism_aware_gap``.
    """
    out = {
        "vuln_det": det.bayes_vulnerability(),
        "vuln_rtg": rtg.bayes_vulnerability(),
    }
    out["gap_value"] = out["vuln_det"] - out["vuln_rtg"]
    if predicate is not None:
        out["pred_vuln_det"] = det.predicate_vulnerability(predicate)
        out["pred_vuln_rtg"] = rtg.predicate_vulnerability(predicate)
        out["gap_predicate"] = out["pred_vuln_det"] - out["pred_vuln_rtg"]
        out["max_pred_post_det"] = det.max_predicate_posterior(predicate)
        out["max_pred_post_rtg"] = rtg.max_predicate_posterior(predicate)
    return out


def sparsity_report(m: Mechanism) -> Dict[str, float]:
    """Theorem 2 numerics: support size vs the bound |V| + (#active posterior rows)."""
    V = len(m.lattice.values)
    supp = len(m.support())
    return {"n_values": V, "support_size": supp, "avg_nodes_per_value": supp / V}
