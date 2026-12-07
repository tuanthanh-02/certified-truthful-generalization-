"""Machine-readable certificate attached to every released document (design §4.6)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class Certificate:
    alpha: float
    delta: float
    n_calib: int
    adversary_ensemble: List[str]
    attribute_groups: Dict[str, float]      # group -> α_g actually used
    lambda_hat: Dict[str, Optional[float]]  # group -> λ̂_g (None = not certifiable on grid)
    decoy_rates: Dict[str, float]           # family -> π_a
    abstained: bool
    weights_used: bool = False
    rho: Optional[float] = None
    rho_s: Optional[float] = None
    notes: List[str] = field(default_factory=list)
    version: str = "rtg-cert-0.1"

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "Certificate":
        d = json.loads(s)
        return cls(**d)

    def summary(self) -> str:
        lam = ", ".join(f"{g}: {('%.3f' % v) if v is not None else 'n/a'}" for g, v in self.lambda_hat.items())
        return (f"certified E[leak] ≤ {self.alpha} (δ={self.delta}, n={self.n_calib}, "
                f"ensemble={len(self.adversary_ensemble)}) λ̂ = {{{lam}}}; "
                f"{'ABSTAINED' if self.abstained else 'released'}")
