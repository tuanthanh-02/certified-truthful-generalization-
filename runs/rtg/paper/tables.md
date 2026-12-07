# Paper tables — assembled, not typed

Every figure below is re-read from the artifact named under it.  Nothing here is retyped from prose, because retyped figures in this project survived two lattice revisions unchanged.

## Table 1 — RTG against the best deterministic mechanism, at the matched posterior

Headline rows at `room = 0.35`.  Both rows of every comparison sit at the posterior Det-OPT achieves, never at a shared ρ: a deterministic truthful baseline is a feasible point of the MILP only at its *own* posterior.  Det-OPT is certified optimal for its class.

| benchmark | attribute | \|V\| | ρ_min | E[cost] det → RTG | suppressed det → RTG | MI det → RTG | **V at cost ≤ det** |
|---|---|---|---|---|---|---|---|
| TAB | DATETIME | 4037 | 0.0080 | 1.401 → **1.377** | 0.1% → **0.1%** | 7.875 → 7.914 | **0.130** |
| TAB | HEALTH | 78 | 0.0939 | 1.749 → **1.548** | 11.5% → **3.8%** | 2.843 → 3.095 | **0.255** |
| TAB | LOC | 458 | 0.0676 | 1.116 → **1.101** | 1.5% → **1.1%** | 3.625 → 3.620 | **0.250** |
| TAB | NATIONALITY | 41 | 0.2713 | 3.065 → **2.941** | 7.3% → **2.4%** | 2.041 → 1.975 | **0.395** |
| TAB | OCCUPATION | 27 | 0.4083 | 1.664 → **1.418** | 55.6% → **22.2%** | 1.336 → 1.632 | **0.438** |
| TAB | ORG | 18 | 0.2249 | 1.186 → **1.186** | 50.0% → **27.8%** | 0.694 → 0.774 | **0.285** |
| TAB | POLITICS | 52 | 0.1822 | 1.391 → **1.239** | 25.0% → **11.5%** | 2.240 → 2.423 | **0.229** |
| Adult | education | 16 | 0.3269 | 1.584 → **1.337** | 75.0% → **25.0%** | 0.979 → 1.130 | **0.355** |
| Adult | marital-status | 7 | 0.4656 | 1.941 → **1.860** | 71.4% → **14.3%** | 0.325 → 0.458 | **0.473** |
| Adult | native-country | 41 | 0.9131 | 2.936 → **2.017** | 53.7% → **7.3%** | 0.285 → 0.336 | **0.913** |
| Adult | occupation | 14 | 0.1331 | 1.833 → **1.732** | 71.4% → **50.0%** | 0.651 → 0.883 | **0.187** |
| R2 | BIRTHPLACE | 665 | 0.0141 | 1.143 → **1.117** | 0.0% → **0.0%** | 3.759 → 3.770 | **0.098** |
| R2 | BIRTH_DECADE | 48 | 0.1308 | 1.003 → **1.003** | 6.2% → **4.2%** | 1.079 → 1.077 | **0.178** |
| R2 | CITIZENSHIP | 106 | 0.4146 | 3.339 → **3.073** | 40.6% → **9.4%** | 1.767 → 2.161 | **0.438** |
| R2 | OCCUPATION | 24 | 0.0551 | 1.178 → **1.178** | 20.8% → **20.8%** | 1.918 → 1.918 | **0.207** |

Source: the `rtg_gains*` and `rtg_frontier*` artifacts of TAB, Adult, R2 under `runs/rtg/e1/`.

> **Travels with this table.** The cost column is an **integrality gap**: RTG is the LP and Det-OPT is the same LP with binary variables, so `cost(RTG) ≤ cost(Det-OPT)` holds by construction and only its *size* is empirical. Say so in the text rather than letting a reviewer find it.

## Table 2 — the whole sweep, axis by axis (win / tie / loss for RTG)

47 TAB cells, 28 Adult cells, 28 R2 cells, every ρ in the grid.

| axis | TAB | Adult | R2 | total |
|---|---|---|---|---|
| `cost` | 40/7/0 | 23/5/0 | 19/9/0 | **82/21/0** |
| `suppressed` | 40/4/3 | 21/7/0 | 15/12/1 | **76/23/4** |
| `mutual_information` | 37/3/7 | 21/5/2 | 13/9/6 | **71/17/15** |
| `bayes_vulnerability` | 7/7/33 | 3/12/13 | 6/11/11 | **16/30/57** |

Source: the `rtg_gains*` artifacts under `runs/rtg/e1/`.

> **Travels with this table.** `cost` is the only axis with no losses. `suppressed` has 4 (BIRTHPLACE, HEALTH, at tight ρ: room 0.02, room 0.05, room 0.2, room 0.7), and the reason belongs in the text: `suppressed` counts values **uniformly** while `cost` and MI weight them by prior mass, so a mechanism can send rare values to ⊤ to release heavy ones precisely — losing the count axis and winning both mass-weighted ones. They encode two different notions of fairness.

## Table 3 — RTG at the vulnerability floor `V = ρ_min` (the qualitative separation)

| benchmark | cells at the floor | of them, releasing information |
|---|---|---|
| TAB | **49 / 49** | **46** |
| Adult | **28 / 28** | **23** |
| R2 (DB-Bio) | **28 / 28** | **24** |
| **total** | **105 / 105** | **93** |

Source: `runs/rtg/e1/vuln_floor.json`, `runs/rtg/e1/vuln_floor_adult.json`, `runs/rtg/e1/vuln_floor_r2.json`.

> **Travels with this table, and this is the claim to lead on.** Every mechanism obeys `V ≥ π(v*) = ρ_min`. For a deterministic `g`, `V = Σ_r max_{v ∈ g⁻¹(r)} π(v)`, which exceeds `ρ_min` strictly once two groups are non-empty — so *deterministic and at the floor* forces `g ≡ ⊤`, i.e. zero bits. Each informative cell above is therefore a point the whole deterministic class cannot reach. Unlike the cost gap this is **not** a relaxation artifact. The cap is set to ρ_min exactly, so a cell is feasible or not — no tolerance to argue over.

> **And the 12 cells that release nothing are predicted.** Informative release at the floor is possible **iff ρ ≥ 1/n\***, where `n*` is the number of values under the widest non-⊤ node truthful for every prior mode. The rule calls **105 of 105** cells correctly, 0 mispredicted; the silent ones are **TAB/HEALTH** (`n*` = 4), **Adult/occupation** (`n*` = 2), **R2/OCCUPATION** (`n*` = 4) — a prior mode with almost nothing to hide behind. So this column's shortfall is a property of the hierarchy, readable before any LP is solved. Source `runs/rtg/e1/floor_informative.json`.

## Table 4 — RTG against the classical models, each read at the posterior it achieves

| | TAB | Adult | R2 | total |
|---|---|---|---|---|
| cells certified optimal for their class | 54 | 36 | 36 | **126** |
| excluded (baseline reaches posterior 1) | 4 | 3 | 2 | 9 |
| RTG strictly cheaper | 39 | 22 | 24 | **85 / 117** |
| tie | 11 | 11 | 10 | 32 |
| RTG loses | 0 | 0 | 0 | **0** |
| baseline driven to ⊤ while RTG still releases | **19** | **15** | **10** | **44** |

Source: the `tier_a*` artifacts under `runs/rtg/e1/`.

> **Travels with this table.** The last row, not the cost gap, is the comparison worth making. Each baseline is the *cheapest* deterministic generalization satisfying its own model, by MILP, checked against exhaustive enumeration on a small lattice — none is a straw man. Every baseline is read at **its own** posterior: none of the three bounds `max P(v|r)`, so at a shared ρ a classical partition can be cheaper than Det-OPT *and* leakier. t-closeness is the variational-distance definition, under which the constraint on a partition is exactly `class mass ≥ 1 − t`; the EMD definition does not reduce that way. β-likeness's β is **multiplicative** and is not this project's ρ.

