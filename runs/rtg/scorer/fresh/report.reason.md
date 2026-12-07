# E0 row 2 — lattice scorer vs the lattice-aware judge (Qwen3.6-27B, reasoning), fresh pairs

295 pairs of 300, drawn evenly over the families, so the pooled figure describes these strata and not a run's mix. No judge answer: 5.

**κ = 0.851** [0.778, 0.914] (document bootstrap); §4.7 wants ≥ 0.8 → **keep the scorer**

| family | pairs | κ | agree | scorer > matcher | scorer < matcher | no node |
|---|---|---|---|---|---|---|
| DATETIME | 55 | 1.000 | 1.000 | 0 | 0 | 26 |
| HEALTH | 20 | 0.524 | 0.750 | 5 | 0 | 2 |
| LOC | 54 | 0.769 | 0.944 | 3 | 0 | 14 |
| NATIONALITY | 54 | 1.000 | 1.000 | 0 | 0 | 19 |
| OCCUPATION | 52 | 0.846 | 0.923 | 2 | 2 | 5 |
| ORG | 53 | 0.622 | 0.830 | 6 | 3 | 2 |
| POLITICS | 7 | 1.000 | 1.000 | 0 | 0 | 5 |

| scorer ↓ matcher → | 1 | 0.5 | 0 |
|---|---|---|---|
| 1 | 97 | 1 | 13 |
| 0.5 | 0 | 2 | 2 |
| 0 | 5 | 0 | 175 |

Unmapped guesses by family: {'NATIONALITY': 19, 'DATETIME': 26, 'POLITICS': 5, 'OCCUPATION': 5, 'ORG': 2, 'HEALTH': 2, 'LOC': 14}
