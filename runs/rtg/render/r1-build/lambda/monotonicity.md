# Λ monotonicity — r1-build, ρ = 0.5, ω = 0 (E0 row 6)

4 λ points, 326 documents, fitted on 159 and scored on 167.  10,523 entities appear at every λ point.

## The mechanism's nesting (exact, no adversary)

63,138 (entity, λ_i < λ_j) pairs where the entity appears at both.  A violation is a released node at λ_j that is **not** the same as, or an ancestor of, the node at λ_i.

**0 violations (0.0000%)**

## The adversary's loss along Λ — metric `release`

release-attributable, max(0, score(r) − score(⊤)) — the loss the certificate uses.

| member | λ6 | λ7 | λ8 | λ9 |
|---|---|---|---|---|
| a3plus | 0.163 | 0.064 | 0.012 | 0.000 |
| bayes | 0.171 | 0.089 | 0.007 | 0.000 |
| CPA | 0.366 | 0.291 | 0.000 | 0.000 |
| P | 0.163 | 0.111 | 0.034 | 0.000 |
| P_A0 | 0.283 | 0.221 | 0.031 | 0.000 |
| S | 0.282 | 0.207 | 0.065 | 0.000 |
| L | 0.379 | 0.308 | 0.081 | 0.000 |

### Out-of-order pairs (E0 row 6 wants ≤ 5%)

| member | entities counted | documents | out-of-order pairs | rate | docs with any |
|---|---|---|---|---|---|
| a3plus | every entity at that λ | 167 | 9 / 1,002 | **0.90%** | 8 |
| bayes | every entity at that λ | 167 | 0 / 1,002 | **0.00%** | 0 |
| CPA | every entity at that λ | 167 | 0 / 1,002 | **0.00%** | 0 |
| P | every entity at that λ | 167 | 36 / 1,002 | **3.59%** | 31 |
| P_A0 | every entity at that λ | 167 | 14 / 1,002 | **1.40%** | 14 |
| S | every entity at that λ | 167 | 21 / 1,002 | **2.10%** | 21 |
| L | every entity at that λ | 167 | 6 / 1,002 | **0.60%** | 6 |
| a3plus | entities common to all λ | 167 | 9 / 1,002 | **0.90%** | 8 |
| bayes | entities common to all λ | 167 | 0 / 1,002 | **0.00%** | 0 |
| CPA | entities common to all λ | 167 | 0 / 1,002 | **0.00%** | 0 |
| P | entities common to all λ | 167 | 36 / 1,002 | **3.59%** | 31 |
| P_A0 | entities common to all λ | 167 | 14 / 1,002 | **1.40%** | 14 |
| S | entities common to all λ | 167 | 21 / 1,002 | **2.10%** | 21 |
| L | entities common to all λ | 167 | 6 / 1,002 | **0.60%** | 6 |

A document is counted only where it has a loss at all 4 λ points of this run; the suffix-max of §4.7 repairs the rest, and this is the rate it repairs.

## The adversary's loss along Λ — metric `score`

raw §4.7 partial-credit score.

| member | λ6 | λ7 | λ8 | λ9 |
|---|---|---|---|---|
| a3plus | 0.254 | 0.172 | 0.122 | 0.117 |
| bayes | 0.267 | 0.183 | 0.103 | 0.097 |
| L | 0.275 | 0.201 | 0.129 | 0.122 |

**CPA, P, P_A0, S are not in this table.** Those members are scored by experiments/p_member.py on the `release` metric alone — the one the certificate uses — so they have no row here, and `L` above is the max over the members that do.

### Out-of-order pairs (E0 row 6 wants ≤ 5%)

| member | entities counted | documents | out-of-order pairs | rate | docs with any |
|---|---|---|---|---|---|
| a3plus | every entity at that λ | 167 | 69 / 1,002 | **6.89%** | 42 |
| bayes | every entity at that λ | 167 | 3 / 1,002 | **0.30%** | 2 |
| CPA | every entity at that λ | 0 | 0 / 0 | **nan%** | 0 |
| P | every entity at that λ | 0 | 0 / 0 | **nan%** | 0 |
| P_A0 | every entity at that λ | 0 | 0 / 0 | **nan%** | 0 |
| S | every entity at that λ | 0 | 0 / 0 | **nan%** | 0 |
| L | every entity at that λ | 167 | 40 / 1,002 | **3.99%** | 31 |
| a3plus | entities common to all λ | 167 | 69 / 1,002 | **6.89%** | 42 |
| bayes | entities common to all λ | 167 | 3 / 1,002 | **0.30%** | 2 |
| CPA | entities common to all λ | 0 | 0 / 0 | **nan%** | 0 |
| P | entities common to all λ | 0 | 0 / 0 | **nan%** | 0 |
| P_A0 | entities common to all λ | 0 | 0 / 0 | **nan%** | 0 |
| S | entities common to all λ | 0 | 0 / 0 | **nan%** | 0 |
| L | entities common to all λ | 167 | 40 / 1,002 | **3.99%** | 31 |

A document is counted only where it has a loss at all 4 λ points of this run; the suffix-max of §4.7 repairs the rest, and this is the rate it repairs.
