# Where the price of determinism lives — the phase diagram

`where_rtg_wins.py` reports marginals, which hide the shape. The gain is not spread over the grid: it sits in one corner, and two of that corner's boundaries are **exactly** zero rather than merely small.

Synthetic balanced lattices, 128 cells over prior skew × how far ρ is placed from ρ_min to 1, averaged over the 8 (depth, branch) structures at each point.  `saved` is Det-OPT's expected cost minus RTG's **at the posterior Det-OPT achieves**.

## Mean `saved`, as a percentage of Det-OPT's cost

| prior skew | ρ at 0.1 | ρ at 0.25 | ρ at 0.5 | ρ at 0.75 |
|---|---|---|---|---|
| **0** | **0** | **0** | **0** | **0** |
| **0.5** | 3.86% | 6.02% | 3.11% | **0** |
| **1** | 24.53% | 19.18% | 3.09% | **0** |
| **1.5** | 36.59% | 26.93% | 2.90% | **0** |

## The two exact boundaries

- **A uniform prior costs nothing to be deterministic about.** At skew 0 the saving is exactly 0 in all 32 cells (max |saved| = 0.0e+00). With π flat, the best deterministic mechanism is already the LP optimum, and RTG buys nothing.
- **A loose bound costs nothing either.** At ρ placed 0.75 of the way to 1 the saving is exactly 0 in all 32 cells. Room above ρ_min is room a partition can use.
- So the gain lives where the bound is **tight** and the prior is **skewed**: the corner peaks at 36.6% on average, and 48.9% in the best single cell (|V| = 27, 3 levels, skew 1.5, ρ at 0.1).

## One non-monotonicity, which the figure shows before any text could hide it

The tightest ρ is **not** always where the gain is largest:

| prior skew | at ρ 0.1 | beaten by | there |
|---|---|---|---|
| 0.5 | 3.86% | ρ at 0.25 | 6.02% |

At a mildly skewed prior ρ_min is already low, so the tightest placement leaves a partition little to lose and the gap peaks slightly further out. It does not move the corner, and saying so costs one sentence.

## The limitation, stated as the design rule it is

The cost gap is positive in **35 of 128** cells. A reviewer who reads that as "the method is narrow" has conflated the paper's two comparisons, and the caption must separate them:

- the **qualitative** separation — Theorem 1's floor, where no deterministic mechanism can release anything at all — holds in **every** cell of both real benchmarks, and is not a cost comparison;
- this diagram is the **quantitative** cost gap against Det-OPT, which is true by construction (RTG is the LP optimum for the same objective under the same bound) and is only *sized* here.

So the honest reading is: use RTG when the posterior bound is tight or the prior is skewed — which is exactly the regime a privacy requirement puts you in — and know that at a loose bound on flat data a partition is already optimal.

Rows that are identically zero: skew 0. Columns that are identically zero: ρ at 0.75.

Figure: `runs/rtg/e1/fig_phase.png` (and `.pdf`).  Source: `runs/rtg/e1/where_rtg_wins.json`.

