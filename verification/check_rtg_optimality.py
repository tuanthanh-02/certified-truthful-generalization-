"""Independent optimality check for the RTG LP (Paper 2, design §4.2).

Tiny lattice: ⊤ -> {A: [a1, a2], B: [b1]}.  Each value can go to its leaf, its group node, or ⊤.
We enumerate every mechanism on a simplex grid (vectorised), keep those satisfying
P(v|r) ≤ β and P(s|r) ≤ β_s (s = {a1, a2}) computed *directly as ratios* (not via the LP rows),
and compare the best grid cost with the LP optimum.  Correctness requires LP ≤ grid (no feasible
point beats the LP) and the grid to approach the LP as the grid refines.
"""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from rtg.lattice import Lattice  # noqa: E402
from rtg.rtg import solve_rtg  # noqa: E402

lat = Lattice.from_tree({"T": {"A": ["a1", "a2"], "B": ["b1"]}})
prior = {"a1": 0.15, "a2": 0.05, "b1": 0.80}
pred = {"s": {"a1": 1, "a2": 1, "b1": 0}}
cost = lat.cost


def simplex(step):
    k = int(round(1 / step))
    pts = [(i * step, j * step, 1 - (i + j) * step) for i in range(k + 1) for j in range(k + 1 - i)]
    return np.array(pts)


def grid_opt(beta, beta_s, step):
    S = simplex(step)                     # columns: leaf, group, top
    n = len(S)
    pa1, pa2, pb1 = prior["a1"], prior["a2"], prior["b1"]
    best = np.inf
    # broadcast over (a2, b1); loop over a1
    A2 = S[:, None, :]                    # [n,1,3]
    B1 = S[None, :, :]                    # [1,n,3]
    for qa1 in S:
        # joint masses per node
        j_a1 = {"a1": pa1 * qa1[0], "A": pa1 * qa1[1], "T": pa1 * qa1[2]}
        jA_a2 = pa2 * A2[..., 1]; jT_a2 = pa2 * A2[..., 2]; jleaf_a2 = pa2 * A2[..., 0]
        jB_b1 = pb1 * B1[..., 1]; jT_b1 = pb1 * B1[..., 2]; jleaf_b1 = pb1 * B1[..., 0]
        # node A: values a1, a2  (both in s)
        PA = j_a1["A"] + jA_a2
        okA = (np.maximum(j_a1["A"], jA_a2) <= beta * PA + 1e-12) & ((j_a1["A"] + jA_a2) <= beta_s * PA + 1e-12)
        # node T: a1, a2, b1
        PT = j_a1["T"] + jT_a2 + jT_b1
        okT = (np.maximum(np.maximum(j_a1["T"], jT_a2), jT_b1) <= beta * PT + 1e-12) & \
              ((j_a1["T"] + jT_a2) <= beta_s * PT + 1e-12)
        # leaves and B are singletons: posterior 1 if released at all
        ok_leaf_a1 = (j_a1["a1"] <= 1e-15) | ((1.0 <= beta) & (1.0 <= beta_s))
        ok_leaf_a2 = (jleaf_a2 <= 1e-15) | ((1.0 <= beta) & (1.0 <= beta_s))
        ok_leaf_b1 = (jleaf_b1 <= 1e-15) | (1.0 <= beta)          # b1 not in s
        ok_B = (jB_b1 <= 1e-15) | (1.0 <= beta)
        ok = okA & okT & ok_leaf_a1 & ok_leaf_a2 & ok_leaf_b1 & ok_B
        c = (j_a1["A"] * cost["A"] + j_a1["T"] * cost["T"]
             + jA_a2 * cost["A"] + jT_a2 * cost["T"] + jB_b1 * cost["B"] + jT_b1 * cost["T"])
        c = np.where(ok, c, np.inf)
        best = min(best, float(c.min()))
    return best


all_ok = True
for beta, beta_s in [(1.0, 0.5), (0.9, 0.4), (0.85, 0.3), (0.95, 0.25)]:
    m = solve_rtg(lat, prior, beta, beta_s, pred)
    lp = m.expected_cost()
    g1 = grid_opt(beta, beta_s, 0.1)
    g2 = grid_opt(beta, beta_s, 0.05)
    ok = (m.status == "ok") and lp <= g2 + 1e-9 and lp <= g1 + 1e-9 and g2 <= g1 + 1e-12 and (g2 - lp) < 0.03
    all_ok &= ok
    print(f"beta={beta:.2f} beta_s={beta_s:.2f}: LP={lp:.4f}  grid(0.1)={g1:.4f}  grid(0.05)={g2:.4f}  "
          f"{'OK' if ok else 'FAIL'}")
print("RTG LP optimality check:", "PASSED" if all_ok else "FAILED")
