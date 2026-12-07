"""Decoy redaction — the existence channel (design §3.2, §4.3).

z ∈ {0,1}: the subject's document actually contains an attribute of family a.
ρ ∈ {0,1}: the released document contains an edit of family a.

A mechanism that edits only when the attribute is present gives
P(ρ=1 | z=1) = 1 and P(ρ=1 | z=0) = 0, hence P(z=1 | ρ=1) = 1: the mere
presence of a redaction reveals the attribute's existence.

Decoy redaction adds a harmless same-family edit with probability π_a when
z = 0, so P(ρ=1 | z=0) = π_a and

    P(z=1 | ρ=1) = p1 / (p1 + π_a · p0),        p1 = P(z=1), p0 = 1 - p1.

Requiring P(z=1 | ρ=1) ≤ ρ_e gives the closed form

    π_a ≥ p1 (1 - ρ_e) / (ρ_e · p0).

Feasibility: the smallest achievable posterior is p1 (at π_a = 1, the
redaction carries no information), so ρ_e must be ≥ p1; ρ_e ≥ 1 needs no
decoys at all.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DecoyResult:
    rate: float            # π_a actually used (clipped to [0, 1])
    required: float        # un-clipped closed-form value
    achieved_posterior: float  # P(z=1 | ρ=1) with ``rate``
    feasible: bool
    note: str = ""


def existence_posterior(p1: float, rate: float) -> float:
    """P(z=1 | ρ=1) for decoy rate ``rate``."""
    p0 = 1.0 - p1
    denom = p1 + rate * p0
    return 1.0 if denom <= 0 else p1 / denom


def decoy_rate(p1: float, rho_e: float) -> DecoyResult:
    """Closed-form decoy rate π_a for prior p1 = P(z=1) and target ρ_e."""
    if not (0.0 <= p1 <= 1.0):
        raise ValueError("p1 must be in [0, 1]")
    if rho_e <= 0:
        raise ValueError("rho_e must be positive")
    p0 = 1.0 - p1
    if p1 == 0.0:
        return DecoyResult(0.0, 0.0, 0.0, True, "attribute never present: no decoys needed")
    if rho_e >= 1.0:
        return DecoyResult(0.0, 0.0, existence_posterior(p1, 0.0), True, "rho_e >= 1: no constraint")
    if p0 == 0.0:
        return DecoyResult(1.0, float("inf"), 1.0, False, "attribute always present: existence is public")
    required = p1 * (1.0 - rho_e) / (rho_e * p0)
    if required > 1.0 + 1e-12:
        # even π_a = 1 leaves P(z=1|ρ=1) = p1 > ρ_e
        return DecoyResult(1.0, required, existence_posterior(p1, 1.0), False,
                           f"rho_e={rho_e:.3f} < prior p1={p1:.3f}: unattainable by decoys")
    rate = min(1.0, max(0.0, required))
    return DecoyResult(rate, required, existence_posterior(p1, rate), True, "")


def expected_decoy_edits(p1: float, rate: float, n_docs: int) -> float:
    """Expected number of decoy edits over n documents (utility cost of the channel fix)."""
    return float(n_docs * (1.0 - p1) * rate)
