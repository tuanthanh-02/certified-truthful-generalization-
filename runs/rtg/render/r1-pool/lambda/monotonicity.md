# Λ monotonicity — r1-pool, ρ = 0.5, ω = 0 (E0 row 6)

4 λ points, 780 documents, fitted on 382 and scored on 780.  17,829 entities appear at every λ point.

## The mechanism's nesting (exact, no adversary)

106,974 (entity, λ_i < λ_j) pairs where the entity appears at both.  A violation is a released node at λ_j that is **not** the same as, or an ancestor of, the node at λ_i.

**0 violations (0.0000%)**

## The adversary's loss along Λ — metric `release`

release-attributable, max(0, score(r) − score(⊤)) — the loss the certificate uses.

| member | λ6 | λ7 | λ8 | λ9 |
|---|---|---|---|---|
| a3plus | 0.206 | 0.096 | 0.023 | 0.000 |
| bayes | 0.208 | 0.099 | 0.008 | 0.000 |
| CPA | 0.350 | 0.254 | 0.000 | 0.000 |
| P | 0.228 | 0.143 | 0.054 | 0.000 |
| P_A0 | 0.274 | 0.195 | 0.047 | 0.000 |
| S | 0.289 | 0.199 | 0.061 | 0.000 |
| L | 0.385 | 0.296 | 0.092 | 0.000 |

### Out-of-order pairs (E0 row 6 wants ≤ 5%)

| member | entities counted | documents | out-of-order pairs | rate | docs with any |
|---|---|---|---|---|---|
| a3plus | every entity at that λ | 780 | 60 / 4,680 | **1.28%** | 53 |
| bayes | every entity at that λ | 780 | 1 / 4,680 | **0.02%** | 1 |
| CPA | every entity at that λ | 780 | 0 / 4,680 | **0.00%** | 0 |
| P | every entity at that λ | 780 | 184 / 4,680 | **3.93%** | 151 |
| P_A0 | every entity at that λ | 780 | 203 / 4,680 | **4.34%** | 179 |
| S | every entity at that λ | 780 | 147 / 4,680 | **3.14%** | 137 |
| L | every entity at that λ | 780 | 68 / 4,680 | **1.45%** | 65 |
| a3plus | entities common to all λ | 780 | 60 / 4,680 | **1.28%** | 53 |
| bayes | entities common to all λ | 780 | 1 / 4,680 | **0.02%** | 1 |
| CPA | entities common to all λ | 780 | 0 / 4,680 | **0.00%** | 0 |
| P | entities common to all λ | 780 | 184 / 4,680 | **3.93%** | 151 |
| P_A0 | entities common to all λ | 780 | 203 / 4,680 | **4.34%** | 179 |
| S | entities common to all λ | 780 | 147 / 4,680 | **3.14%** | 137 |
| L | entities common to all λ | 780 | 68 / 4,680 | **1.45%** | 65 |

A document is counted only where it has a loss at all 4 λ points of this run; the suffix-max of §4.7 repairs the rest, and this is the rate it repairs.

## The adversary's loss along Λ — metric `score`

raw §4.7 partial-credit score.

| member | λ6 | λ7 | λ8 | λ9 |
|---|---|---|---|---|
| a3plus | 0.334 | 0.244 | 0.175 | 0.159 |
| bayes | 0.293 | 0.184 | 0.095 | 0.087 |
| L | 0.340 | 0.254 | 0.176 | 0.160 |

**CPA, P, P_A0, S are not in this table.** Those members are scored by experiments/p_member.py on the `release` metric alone — the one the certificate uses — so they have no row here, and `L` above is the max over the members that do.

### Out-of-order pairs (E0 row 6 wants ≤ 5%)

| member | entities counted | documents | out-of-order pairs | rate | docs with any |
|---|---|---|---|---|---|
| a3plus | every entity at that λ | 780 | 289 / 4,680 | **6.18%** | 211 |
| bayes | every entity at that λ | 780 | 7 / 4,680 | **0.15%** | 4 |
| CPA | every entity at that λ | 0 | 0 / 0 | **nan%** | 0 |
| P | every entity at that λ | 0 | 0 / 0 | **nan%** | 0 |
| P_A0 | every entity at that λ | 0 | 0 / 0 | **nan%** | 0 |
| S | every entity at that λ | 0 | 0 / 0 | **nan%** | 0 |
| L | every entity at that λ | 780 | 257 / 4,680 | **5.49%** | 191 |
| a3plus | entities common to all λ | 780 | 289 / 4,680 | **6.18%** | 211 |
| bayes | entities common to all λ | 780 | 7 / 4,680 | **0.15%** | 4 |
| CPA | entities common to all λ | 0 | 0 / 0 | **nan%** | 0 |
| P | entities common to all λ | 0 | 0 / 0 | **nan%** | 0 |
| P_A0 | entities common to all λ | 0 | 0 / 0 | **nan%** | 0 |
| S | entities common to all λ | 0 | 0 / 0 | **nan%** | 0 |
| L | entities common to all λ | 780 | 257 / 4,680 | **5.49%** | 191 |

A document is counted only where it has a loss at all 4 λ points of this run; the suffix-max of §4.7 repairs the rest, and this is the rate it repairs.
