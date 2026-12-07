# When is the vulnerability floor informative?  A threshold, verified on every cell

`vuln_floor.py` reports the floor feasible in every cell and informative in **93 of 105**.  The 12 silent cells are not an unexplained shortfall: they are exactly the cells where **ρ < 1/n\***, and `n*` is a property of the lattice above the prior mode that can be computed before any mechanism is solved.

**Theorem.** With `M` the prior modes, `A` the nodes truthful for every mode and `n* = max{ #values valid at r : r ∈ A, r ≠ ⊤ }`, a truthful mechanism with `V = ρ_min` and `I(V;R) > 0` under `max_v P(v|r) ≤ ρ` exists **iff ρ ≥ 1/n\***.  Proof in `experiments/floor_informative.py`; the three steps are the support (the floor confines every release to `A`), necessity (`P(v*|r) ≥ 1/n_r` because the floor makes `v*` the joint mode) and sufficiency (equalise the joints at the node attaining `n*`).

## The prediction against the measurement

| | cells |
|---|---|
| the threshold predicts informativeness correctly | **105 of 105** |
| mispredicted | **0** |

The agreement is exact: there is no cell where the floor is informative below the threshold, and none where it is silent above it. So the 12 silent cells are a **prediction of the theorem**, not a limitation of the solver.

**And R2 is an out-of-sample test of it.** The threshold was derived while looking only at TAB and Adult; R2 entered the grid afterwards, contributing 28 cells of which 4 are silent, and the rule called every one of them without being refitted. A rule that had been tuned to the first two benchmarks would not do that.

## The threshold per family

`n*` counts the values under the finest non-⊤ node that is truthful for every prior mode — the widest group the mode can hide in. A mode sitting under a *thin* node needs a loose ρ before anything can be released at the floor.

| benchmark | family | \|V\| | ρ_min | modes | `n*` | node | **ρ\* = 1/n\*** | cells informative |
|---|---|---|---|---|---|---|---|---|
| TAB | DATETIME | 4037 | 0.0080 | 1 | **1457** | `decade:1990s` | **0.0007** | 7 / 7 |
| TAB | HEALTH | 78 | 0.0939 | 1 | **4** | `care:ANY` | **0.2500** | 4 / 7 |
| TAB | LOC | 458 | 0.0676 | 1 | **106** | `region:142` | **0.0094** | 7 / 7 |
| TAB | NATIONALITY | 41 | 0.2713 | 1 | **12** | `region:142` | **0.0833** | 7 / 7 |
| TAB | OCCUPATION | 27 | 0.4083 | 1 | **6** | `isco:2` | **0.1667** | 7 / 7 |
| TAB | ORG | 18 | 0.2249 | 1 | **9** | `group:a public authority` | **0.1111** | 7 / 7 |
| TAB | POLITICS | 52 | 0.1822 | 1 | **6** | `a Kurdish political movement` | **0.1667** | 7 / 7 |
| Adult | education | 16 | 0.3269 | 1 | **6** | `a secondary education` | **0.1667** | 7 / 7 |
| Adult | marital-status | 7 | 0.4656 | 1 | **3** | `partnered` | **0.3333** | 7 / 7 |
| Adult | native-country | 41 | 0.9131 | 1 | **17** | `the Americas` | **0.0588** | 7 / 7 |
| Adult | occupation | 14 | 0.1331 | 1 | **2** | `a skilled trades or farm worker` | **0.5000** | 2 / 7 |
| R2 | BIRTHPLACE | 665 | 0.0141 | 1 | **276** | `region:150` | **0.0036** | 7 / 7 |
| R2 | BIRTH_DECADE | 48 | 0.1308 | 1 | **10** | `century:20` | **0.1000** | 7 / 7 |
| R2 | CITIZENSHIP | 106 | 0.4146 | 1 | **16** | `region:019` | **0.0625** | 7 / 7 |
| R2 | OCCUPATION | 24 | 0.0551 | 1 | **4** | `Artist` | **0.2500** | 3 / 7 |

## What the silent cells are

| benchmark | family | room | ρ | ρ\* = 1/n\* | ρ short by |
|---|---|---|---|---|---|
| TAB | HEALTH | 0.02 | 0.1120 | 0.2500 | 0.1380 |
| TAB | HEALTH | 0.05 | 0.1392 | 0.2500 | 0.1108 |
| TAB | HEALTH | 0.1 | 0.1845 | 0.2500 | 0.0655 |
| Adult | occupation | 0.02 | 0.1505 | 0.5000 | 0.3495 |
| Adult | occupation | 0.05 | 0.1765 | 0.5000 | 0.3235 |
| Adult | occupation | 0.1 | 0.2198 | 0.5000 | 0.2802 |
| Adult | occupation | 0.2 | 0.3065 | 0.5000 | 0.1935 |
| Adult | occupation | 0.35 | 0.4365 | 0.5000 | 0.0635 |
| R2 | OCCUPATION | 0.02 | 0.0740 | 0.2500 | 0.1760 |
| R2 | OCCUPATION | 0.05 | 0.1023 | 0.2500 | 0.1477 |
| R2 | OCCUPATION | 0.1 | 0.1496 | 0.2500 | 0.1004 |
| R2 | OCCUPATION | 0.2 | 0.2441 | 0.2500 | 0.0059 |

They come from **Adult/occupation** (`n*` = 2) and **R2/OCCUPATION** (`n*` = 4) and **TAB/HEALTH** (`n*` = 4) — the mode has almost nothing to hide behind, so the floor stays silent until ρ reaches 1/n\*.  For Adult/occupation that is a *documented design choice* rather than an accident: `rtg/data/adult.py` pairs the ISCO major groups by skill level because 7 of the 10 hold a single Adult category, so the mode's chain passes through a pair.

## Families excluded as structurally degenerate

No node whose pre-image is a proper subset of V with more than one value, so **no** mechanism — deterministic or randomized — can release a bit at any ρ < 1, and a row for them would say nothing about the comparison. Derived from the lattice by `rtg.compare.degenerate_reason`, not from a curated list of names.

- `R2/SEX` — no usable release node: 4 values, 5 nodes, 0 intermediate node(s), none of whose pre-image is a proper subset of V with more than one value
- `TAB/ETHNIC` — no usable release node: 7 values, 9 nodes, 1 intermediate node(s), none of whose pre-image is a proper subset of V with more than one value

Sources: `runs/rtg/e1/vuln_floor.json`, `runs/rtg/e1/vuln_floor_adult.json`, `runs/rtg/e1/vuln_floor_r2.json`.

