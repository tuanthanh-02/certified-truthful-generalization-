"""Conformal Risk Control for a nested anonymizer (design §4.4, Theorem 4).

Setting.  Calibration documents i = 1..n, a λ grid λ_1 < … < λ_m, and losses
L[i, j] = L_i(λ_j) ∈ [0, B] that are non-increasing in j (monotonize first
with ``nesting.monotonize_nonincreasing`` if needed).  R̂_n(λ) = (1/n) Σ_i L_i(λ).

Rule (Angelopoulos, Bates, Fisch, Lei, Schuster, "Conformal Risk Control",
ICLR 2024, Thm 1):

    λ̂ = inf{ λ : (n/(n+1)) · R̂_n(λ) + B/(n+1) ≤ α }      ⇒   E[L_{n+1}(λ̂)] ≤ α

under exchangeability of (L_1, …, L_{n+1}) and right-continuity / monotonicity
of the loss in λ.  (The theorem also gives a lower bound α - 2B/(n+1) when the
loss is left-continuous; we only need the upper bound.)

Extensions implemented here
---------------------------
* group-wise (Bonferroni α/G, or fixed-sequence testing in a pre-specified order),
* ensemble losses L_i(λ) = max_k L_i^{(k)}(λ) (still monotone, Theorem 4),
* weighted CRC under covariate shift following the weighted-conformal
  construction of Tibshirani, Barber, Candès, Ramdas (NeurIPS 2019):
      p_i = w_i / (Σ_j w_j + w_{n+1}),   p_{n+1} = w_{n+1} / (Σ_j w_j + w_{n+1})
      λ̂_w = inf{ λ : Σ_i p_i L_i(λ) + p_{n+1} B ≤ α }
  where w(x) = dP_test(x)/dP_cal(x) is a (estimated) density ratio.  With
  w ≡ 1 this reduces exactly to the unweighted rule.  When the test weight is
  unknown we use the conservative choice w_{n+1} = max_i w_i.  The guarantee is
  exact only if w is the true density ratio; with an estimate ŵ the realized
  risk degrades by an additive term governed by the error of ŵ (design §6,
  Theorem 4-shift; the empirical violation under domain shift is a reported
  quantity, not a hidden assumption).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .nesting import is_nonincreasing, monotonize_nonincreasing


@dataclass
class CRCResult:
    index: Optional[int]      # chosen λ index (None if no λ satisfies the rule)
    lam: Optional[float]
    empirical_risk: Optional[float]   # R̂_n(λ̂)
    bound_value: Optional[float]      # (n/(n+1)) R̂_n + B/(n+1)
    alpha: float
    n: int
    note: str = ""


def _check_losses(L: np.ndarray, B: float) -> np.ndarray:
    L = np.asarray(L, dtype=float)
    if L.ndim != 2:
        raise ValueError("loss matrix must be 2-D (n docs × m lambdas)")
    if np.any(L < -1e-12) or np.any(L > B + 1e-12):
        raise ValueError(f"losses must lie in [0, {B}]")
    if not is_nonincreasing(L):
        raise ValueError("losses must be non-increasing in λ; call monotonize_nonincreasing first")
    return L


def crc_select(L: np.ndarray, lam_grid: Sequence[float], alpha: float, B: float = 1.0) -> CRCResult:
    """λ̂ = inf{λ_j : (n/(n+1)) R̂_n(λ_j) + B/(n+1) ≤ α} on a finite grid."""
    L = _check_losses(L, B)
    n, m = L.shape
    if m != len(lam_grid):
        raise ValueError("lam_grid length must match L.shape[1]")
    risk = L.mean(axis=0)
    bound = (n / (n + 1.0)) * risk + B / (n + 1.0)
    ok = np.where(bound <= alpha + 1e-15)[0]
    if ok.size == 0:
        return CRCResult(None, None, None, None, alpha, n, "no λ on the grid satisfies the rule")
    j = int(ok[0])  # smallest λ (fewest edits) — valid because the bound is non-increasing
    return CRCResult(j, float(lam_grid[j]), float(risk[j]), float(bound[j]), alpha, n)


def crc_select_bruteforce(L: np.ndarray, lam_grid: Sequence[float], alpha: float, B: float = 1.0) -> Optional[int]:
    """Reference implementation: scan all λ in order and return the first that passes."""
    L = np.asarray(L, dtype=float)
    n = L.shape[0]
    for j in range(L.shape[1]):
        if (n / (n + 1.0)) * L[:, j].mean() + B / (n + 1.0) <= alpha + 1e-15:
            return j
    return None


# -----------------------------------------------------------------------------
# ensemble and group-wise
# -----------------------------------------------------------------------------
def ensemble_loss(losses: Sequence[np.ndarray]) -> np.ndarray:
    """L_i(λ) = max_k L_i^{(k)}(λ) over K adversaries (each n × m)."""
    stack = np.stack([np.asarray(x, dtype=float) for x in losses], axis=0)
    return stack.max(axis=0)


def crc_select_groupwise(
    L_by_group: Dict[str, np.ndarray],
    lam_grid: Sequence[float],
    alpha: float,
    B: float = 1.0,
    method: str = "bonferroni",
    order: Optional[Sequence[str]] = None,
) -> Dict[str, CRCResult]:
    """One λ̂_g per attribute group with family-wise control at level α.

    * ``bonferroni``: each group is calibrated at α/G.
    * ``fixed_sequence``: groups are tested in the given ``order`` at the full
      α; the first group whose rule fails stops the sequence (later groups
      get ``index=None``).  Sensible when groups are ordered by priority
      (GDPR Art. 9 first).
    """
    groups = list(L_by_group.keys())
    G = len(groups)
    out: Dict[str, CRCResult] = {}
    if method == "bonferroni":
        for g in groups:
            out[g] = crc_select(L_by_group[g], lam_grid, alpha / G, B)
    elif method == "fixed_sequence":
        seq = list(order) if order is not None else groups
        stopped = False
        for g in seq:
            if stopped:
                out[g] = CRCResult(None, None, None, None, alpha, L_by_group[g].shape[0], "stopped by earlier failure")
                continue
            res = crc_select(L_by_group[g], lam_grid, alpha, B)
            out[g] = res
            if res.index is None:
                stopped = True
    else:
        raise ValueError("method must be 'bonferroni' or 'fixed_sequence'")
    return out


# -----------------------------------------------------------------------------
# weighted CRC (covariate shift)
# -----------------------------------------------------------------------------
def weighted_crc_select(
    L: np.ndarray,
    lam_grid: Sequence[float],
    alpha: float,
    weights: Sequence[float],
    w_test: Optional[float] = None,
    B: float = 1.0,
) -> CRCResult:
    """Weighted rule  λ̂_w = inf{λ : Σ_i p_i L_i(λ) + p_{n+1} B ≤ α}  (see module doc)."""
    L = _check_losses(L, B)
    n, m = L.shape
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,) or np.any(w < 0):
        raise ValueError("weights must be a non-negative vector of length n")
    wt = float(np.max(w)) if w_test is None else float(w_test)
    Z = w.sum() + wt
    p = w / Z
    p_test = wt / Z
    risk_w = (p[:, None] * L).sum(axis=0)
    bound = risk_w + p_test * B
    ok = np.where(bound <= alpha + 1e-15)[0]
    if ok.size == 0:
        return CRCResult(None, None, None, None, alpha, n, "no λ satisfies the weighted rule")
    j = int(ok[0])
    return CRCResult(j, float(lam_grid[j]), float(risk_w[j]), float(bound[j]), alpha, n,
                     note=f"weighted (w_test={wt:.3g})")


# -----------------------------------------------------------------------------
# simulation helper used by the tests and the demo
# -----------------------------------------------------------------------------
def synthetic_loss_generator(
    lam_grid: Sequence[float],
    rng: np.random.Generator,
    n: int,
    shift: float = 0.0,
    noise: float = 0.0,
) -> np.ndarray:
    """Draw n monotone loss curves.

    Each document has a difficulty u ~ Beta(2, 2) (+ ``shift``): the adversary
    succeeds fully while λ < u and with probability 0.3·(1-λ) afterwards.
    ``noise`` adds Bernoulli flips that break monotonicity, to exercise the
    monotonization step.
    """
    lam = np.asarray(lam_grid, dtype=float)
    u = np.clip(rng.beta(2.0, 2.0, size=n) + shift, 0.0, 1.0)
    L = np.where(lam[None, :] < u[:, None], 1.0, 0.3 * (1.0 - lam[None, :]))
    if noise > 0:
        flip = rng.random(L.shape) < noise
        L = np.where(flip, rng.random(L.shape), L)
    return np.clip(L, 0.0, 1.0)


def simulate_coverage(
    alpha: float,
    lam_grid: Sequence[float],
    n_cal: int = 200,
    n_test: int = 2000,
    trials: int = 200,
    seed: int = 0,
    shift: float = 0.0,
    noise: float = 0.0,
    generator: Optional[Callable[[np.random.Generator, int], np.ndarray]] = None,
) -> Dict[str, float]:
    """Monte-Carlo check of E[L(λ̂)] ≤ α over random calibration/test splits."""
    rng = np.random.default_rng(seed)
    gen = generator or (lambda r, k: synthetic_loss_generator(lam_grid, r, k, shift=0.0, noise=noise))
    gen_test = generator or (lambda r, k: synthetic_loss_generator(lam_grid, r, k, shift=shift, noise=noise))
    realized = []
    chosen = []
    for _ in range(trials):
        Lc = monotonize_nonincreasing(gen(rng, n_cal))
        Lt = monotonize_nonincreasing(gen_test(rng, n_test))
        res = crc_select(Lc, lam_grid, alpha)
        if res.index is None:
            realized.append(float(Lt[:, -1].mean()))
            chosen.append(float(lam_grid[-1]))
            continue
        realized.append(float(Lt[:, res.index].mean()))
        chosen.append(res.lam)
    realized_arr = np.asarray(realized)
    return {
        "alpha": alpha,
        "mean_realized_risk": float(realized_arr.mean()),
        "max_realized_risk": float(realized_arr.max()),
        "frac_trials_above_alpha": float((realized_arr > alpha).mean()),
        "mean_lambda_hat": float(np.mean(chosen)),
        "trials": trials,
    }
