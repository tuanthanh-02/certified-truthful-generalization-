"""rtg — Randomized Truthful Generalization with certified leak rates.

Reference implementation of the mechanism-design and certification layer
described in `docs/design.md`.

Modules
-------
lattice      generalization lattice (values, nodes, validity, cost)         §2, §3
rtg          the RTG linear program and the Mechanism object               §4.2, §6
decoy        closed-form decoy rate for the existence channel              §4.3
nesting      nested (cumulative) edit sets along a 1-D parameter λ         §4.4
crc          Conformal Risk Control: plain / group-wise / ensemble / weighted §4.4, §6
adversary    Bayes mechanism-aware, naive, learned-inverter adversaries    §2, §8
certificate  machine-readable certificate                                  §4.6
tabular      tabular instance (synthetic Adult-like table)                 §7
baselines    k-RR, exponential mechanism, Samarati minimal generalization  §8

No LLM is called anywhere in this package; every model interaction is behind
an abstract interface with a deterministic implementation used by the tests.
"""

from .lattice import Lattice
from .rtg import (Mechanism, solve_rtg, deterministic_mechanism, randomization_gap,
                  feasible_thresholds, feasible_rho_grid)
from .adversary import mechanism_aware_gap
from .decoy import decoy_rate
from .crc import crc_select, crc_select_groupwise, weighted_crc_select, ensemble_loss
from .certificate import Certificate

__all__ = [
    "Lattice",
    "Mechanism",
    "solve_rtg",
    "deterministic_mechanism",
    "randomization_gap",
    "mechanism_aware_gap",
    "feasible_thresholds",
    "feasible_rho_grid",
    "decoy_rate",
    "crc_select",
    "crc_select_groupwise",
    "weighted_crc_select",
    "ensemble_loss",
    "Certificate",
]
