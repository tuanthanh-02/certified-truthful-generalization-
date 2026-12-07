"""Nested (cumulative) edit sets along a one-dimensional parameter λ (design §4.4).

Conformal Risk Control needs a family of outputs indexed by λ such that the
loss is monotone non-increasing in λ.  We obtain this by making the edit set
*cumulative*:

    edits(λ) = { k : conf_k ≥ τ(λ) },   τ(λ) = 1 - λ   (decreasing in λ)

so λ > λ' ⇒ edits(λ) ⊇ edits(λ').  Any monotone-decreasing τ works (the
design also mentions "number of feedback rounds" and "minimum generalization
level" as alternative λ's; they are nested by construction if edits are
accumulated across rounds/levels).

If an LLM adversary's empirical loss still violates monotonicity (randomness
in the attacker), ``monotonize_nonincreasing`` replaces the curve with its
suffix maximum  L'(λ_j) = max_{j' ≥ j} L(λ_{j'}),  which (i) dominates the true
loss pointwise and (ii) is non-increasing, so a certificate on L' is also a
certificate on L (design §4.4, "running max").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Set, Tuple

import numpy as np


@dataclass
class Candidate:
    """One candidate edit proposed by the base lister (design §4.1)."""

    cid: str
    subject: str
    family: str
    value: str
    confidence: float  # in [0, 1]
    ladder: List[str]  # ordered generalization nodes, most specific first


class NestedMechanism:
    """Cumulative edit sets edits(λ) over a λ grid in [0, 1]."""

    def __init__(self, candidates: Sequence[Candidate], lam_grid: Sequence[float],
                 tau: Callable[[float], float] = lambda lam: 1.0 - lam) -> None:
        self.candidates = list(candidates)
        self.lam_grid = [float(x) for x in lam_grid]
        if any(b < a for a, b in zip(self.lam_grid, self.lam_grid[1:])):
            raise ValueError("lam_grid must be ascending")
        self.tau = tau
        self.assert_nested()

    def edits(self, lam: float) -> Set[str]:
        thr = self.tau(lam)
        return {c.cid for c in self.candidates if c.confidence >= thr}

    def edit_sets(self) -> List[Set[str]]:
        return [self.edits(lam) for lam in self.lam_grid]

    def assert_nested(self) -> None:
        sets = self.edit_sets()
        for a, b in zip(sets, sets[1:]):
            if not a.issubset(b):
                raise AssertionError("edit sets are not nested along lam_grid")

    def n_edits(self) -> List[int]:
        return [len(s) for s in self.edit_sets()]


def monotonize_nonincreasing(curve: np.ndarray) -> np.ndarray:
    """Suffix maximum along the last axis: L'(j) = max_{j' ≥ j} L(j')."""
    arr = np.asarray(curve, dtype=float)
    return np.flip(np.maximum.accumulate(np.flip(arr, axis=-1), axis=-1), axis=-1)


def is_nonincreasing(curve: np.ndarray, tol: float = 1e-12) -> bool:
    arr = np.asarray(curve, dtype=float)
    return bool(np.all(np.diff(arr, axis=-1) <= tol))
