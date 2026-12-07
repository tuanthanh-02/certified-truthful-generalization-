"""Independent check (outside the package tests): the CRC guarantee E[L(λ̂)] ≤ α under a
Bernoulli loss model different from the one used in the package tests.
"""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from rtg.crc import crc_select  # noqa: E402
from rtg.nesting import monotonize_nonincreasing  # noqa: E402


# --------------------------------------------------------------------------- Paper 2
def bernoulli_losses(rng, n, lam):
    # per-document attack-success probability curve p_i(λ) = a_i * (1 - λ)^b_i, then a Bernoulli
    # draw per λ with a shared uniform, so each realized curve is monotone non-increasing.
    a = rng.uniform(0.2, 1.0, size=n)
    b = rng.uniform(0.5, 3.0, size=n)
    p = a[:, None] * (1.0 - lam[None, :]) ** b[:, None]
    u = rng.random(n)[:, None]
    return (u < p).astype(float)


def check_paper2(trials=400, seed=11):
    rng = np.random.default_rng(seed)
    lam = np.linspace(0, 1, 21)
    ok_all = True
    for alpha in (0.05, 0.1, 0.2, 0.3):
        realized = []
        for _ in range(trials):
            Lc = monotonize_nonincreasing(bernoulli_losses(rng, 150, lam))
            Lt = bernoulli_losses(rng, 4000, lam)
            res = crc_select(Lc, lam, alpha)
            j = res.index if res.index is not None else len(lam) - 1
            realized.append(Lt[:, j].mean())
        m = float(np.mean(realized))
        se = float(np.std(realized) / np.sqrt(trials))
        flag = "OK" if m <= alpha + 2 * se else "VIOLATION"
        ok_all &= flag == "OK"
        print(f"Paper 2 CRC alpha={alpha:.2f}: mean realized risk={m:.4f} (±{se:.4f})  {flag}")
    return ok_all


if __name__ == "__main__":
    ok = check_paper2()
    print("PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)
