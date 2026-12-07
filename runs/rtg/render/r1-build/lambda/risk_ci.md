# How well do the documents pin the certificate's risk down?

Percentile bootstrap over **documents**, B = 10,000, seed 0. λ̂ is the one selected on `r1-build` and is held fixed; the interval is the sampling uncertainty of the empirical risk at it, not the CRC guarantee.

| α | λ̂ | split | documents | risk | 95% interval | one-sided 95% upper | under α? |
|---|---|---|---|---|---|---|---|
| 0.05 | λ9 | r1-build | 167 | 0.0000 | [0.0000, 0.0000] | 0.0000 | **yes** |
| 0.05 | λ9 | r1-pool | 780 | 0.0000 | [0.0000, 0.0000] | 0.0000 | **yes** |
| 0.1 | λ8 | r1-build | 167 | 0.0811 | [0.0741, 0.0880] | 0.0869 | **yes** |
| 0.1 | λ8 | r1-pool | 780 | 0.0917 | [0.0875, 0.0962] | 0.0954 | **yes** |
| 0.15 | λ8 | r1-build | 167 | 0.0811 | [0.0741, 0.0880] | 0.0869 | **yes** |
| 0.15 | λ8 | r1-pool | 780 | 0.0917 | [0.0875, 0.0962] | 0.0954 | **yes** |

The last column is the strict reading: is even the upper end of what the documents allow under the budget?  Where λ̂ = ⊤ the loss is identically zero and the interval is degenerate, which is the certificate saying nothing rather than something precise.

