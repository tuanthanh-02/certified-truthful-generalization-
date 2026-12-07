# E0 rows 6 and 10 — computed, not remembered

`runs/rtg/e0_validity.md` is kept by hand and had both of these as *not yet runnable* after they had become runnable. These two are derived from the artifacts each time.

## Row 6 — monotonicity along Λ (gate: ≤ 5% out-of-order pairs)

| split | CPA | L | P | P_A0 | S | a3plus | bayes | worst | verdict |
|---|---|---|---|---|---|---|---|---|---|
| r1-build | 0.00% | 0.60% | 3.59% | 1.40% | 2.10% | 0.90% | 0.00% | **3.59%** | **passes** |
| r1-pool | 0.00% | 1.45% | 3.93% | 4.34% | 3.14% | 1.28% | 0.02% | **4.34%** | **passes** |

**Row 6 passes** on r1-build, r1-pool.  The suffix-max of §4.7 repairs the rest, and this is the rate it repairs.

## Row 10 — a weaker prompt beating A2 at λ6 (gate: ≤ 10% of documents)

| split | documents | beaten | rate | verdict |
|---|---|---|---|---|
| r1-build | 167 | 98 | **58.7%** | **FAILS** |

**Row 10 FAILS, but the aggregate ladder does not.** `r1-build`: A0 25.6%, A1 26.9%, A2 27.4% --- more information given to the model helps it, slightly and in order. What fails is the per-document comparison: with a handful of slots per document a weaker prompt wins on many of them by chance, so this row as registered measures variance between prompts rather than their ranking.

**What this does and does not license.** It licenses no sentence anywhere in the paper that calls A2 the strongest adversary prompt. It does **not** by itself show the certificate is optimistic: this ladder is measured with the bake-off sampler (`slots_of`, echo-guarded) on the `value` metric, while L is built with `l_slots_of` on the `release` metric. The question it raises — whether P scored at A0 would exceed P's A2 row in L — is answerable only by buying A0 answers on the L sampler, and until that is bought the honest statement is that the prompt ordering is unverified for the ensemble.

## What this means for G0

Of the two rows this file covers, **10 still block**.
 Row 4 (normalizer, self-graded at the threshold) is not computed here because it needs human labels, not an artifact.

