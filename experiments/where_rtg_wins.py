"""Where does RTG actually win?  A structural sweep over lattice shape and prior skew.

Table 1b on Adult says the advantage is real but very uneven: at a matched posterior RTG saves 1.834
levels of cost on native-country (41 values, 4 levels) and **exactly 0.000** on occupation against every
Samarati setting.  Four attributes cannot tell us why, so this sweep varies the structure directly and
asks which regime to put in the main text.

The comparator is **Det-OPT only**.  Samarati, safest-node, k-RR and the exponential mechanism each fail
one of the three properties (truthful / randomized / posterior-bounded), so a cost comparison against them
answers a different question.  Det-OPT is the optimal *deterministic* truthful mechanism under the same
posterior bound — the one thing RTG adds over it is randomization, so cost(Det-OPT) − cost(RTG) at a
matched posterior is exactly the price of determinism, which is the paper's claim to make or drop.

Matched at posterior, not at ρ: RTG's max posterior sits at ρ exactly while Det-OPT's lands wherever its
integral solution allows, so comparing both "at ρ" compares two different protection levels.  Here Det-OPT
runs at ρ, its achieved posterior p is read off, and RTG is re-solved at ρ = p.

    python experiments/where_rtg_wins.py                       # the default grid
    python experiments/where_rtg_wins.py --depths 2,3,4,5 --branch 2,3,4 --skews 0,0.5,1,1.5

Output: runs/rtg/e1/where_rtg_wins.md
"""

import argparse
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtg.baselines import optimal_deterministic_mechanism  # noqa: E402
from rtg.lattice import Lattice  # noqa: E402
from rtg.rtg import feasible_thresholds, solve_rtg  # noqa: E402

OUT = ROOT / "runs" / "rtg" / "e1"


def balanced_lattice(depth: int, branch: int) -> Lattice:
    """A balanced tree: ``branch ** depth`` values at the bottom, one ⊤ on top, cost = level."""
    levels = [[f"v{i}" for i in range(branch ** depth)]]
    while len(levels[-1]) > 1:
        prev = levels[-1]
        k = max(1, len(prev) // branch)
        levels.append([f"n{len(levels)}_{i}" for i in range(k)])
    parent, nodes = {}, []
    for li, layer in enumerate(levels):
        nodes += layer
        if li + 1 < len(levels):
            up = levels[li + 1]
            for i, n in enumerate(layer):
                parent[n] = up[min(i * len(up) // len(layer), len(up) - 1)]
        else:
            for n in layer:
                parent[n] = None
    values = levels[0]
    lat = Lattice(values=values, nodes=nodes, parent=parent, valid=set(),
                  cost={n: 0.0 for n in nodes})
    # valid = (node, value) whenever node is an ancestor-or-self of value; cost = level above the leaves
    for v in values:
        cur, lvl = v, 0
        while cur is not None:
            lat.valid.add((cur, v))
            lat.cost[cur] = float(lvl)
            cur, lvl = parent[cur], lvl + 1
    return Lattice(values=values, nodes=nodes, parent=parent, valid=lat.valid, cost=lat.cost)


def zipf_prior(values, s: float):
    w = [1.0 / (i + 1) ** s for i in range(len(values))]
    t = sum(w)
    return {v: w[i] / t for i, v in enumerate(values)}


def row(depth: int, branch: int, skew: float, rho_mult: float):
    lat = balanced_lattice(depth, branch)
    pr = zipf_prior(lat.values, skew)
    bmin = feasible_thresholds(pr)["beta_min"]
    rho = min(0.999, bmin + rho_mult * (1.0 - bmin))      # ρ placed in the room above ρ_min
    det = optimal_deterministic_mechanism(lat, pr, rho)
    p_det = det.max_value_posterior()
    c_det = det.expected_cost()
    # RTG at the protection Det-OPT actually achieved, not at the ρ both were asked for
    m = solve_rtg(lat, pr, max(p_det, bmin))
    return dict(depth=depth, branch=branch, nvals=len(lat.values), levels=depth, skew=skew,
                rho_mult=rho_mult, bmin=bmin, rho=rho, p_det=p_det, c_det=c_det,
                p_rtg=m.max_value_posterior(), c_rtg=m.expected_cost(),
                saved=c_det - m.expected_cost(),
                saved_rel=(c_det - m.expected_cost()) / c_det if c_det > 1e-9 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depths", default="2,3,4")
    ap.add_argument("--branch", default="2,3,4")
    ap.add_argument("--skews", default="0,0.5,1.0,1.5")
    ap.add_argument("--rho-mult", "--beta-mult", dest="rho_mult", default="0.1,0.25,0.5,0.75")
    args = ap.parse_args()
    depths = [int(x) for x in args.depths.split(",")]
    branches = [int(x) for x in args.branch.split(",")]
    skews = [float(x) for x in args.skews.split(",")]
    mults = [float(x) for x in args.rho_mult.split(",")]

    rows = []
    for d, b, s, bm in itertools.product(depths, branches, skews, mults):
        if b ** d > 128:                      # keep the MILP small enough to stay exact
            continue
        try:
            rows.append(row(d, b, s, bm))
        except Exception as e:                # noqa: BLE001
            print(f"[skip] depth={d} branch={b} skew={s} mult={bm}: {e}", flush=True)
        print(f"  depth={d} branch={b} |V|={b**d} skew={s} mult={bm} → saved "
              f"{rows[-1]['saved']:+.3f}" if rows else "", flush=True)

    rows.sort(key=lambda r: -r["saved"])
    lines = ["# Where does RTG win?  Structural sweep (synthetic balanced lattices)", "",
             "`saved` = E[cost] of Det-OPT minus E[cost] of RTG **at the posterior Det-OPT achieved** — the "
             "price of determinism under the same bound.  ρ is placed `rho_mult` of the way from ρ_min "
             "(= max π, below which nothing is feasible) up to 1.", "",
             "## The 15 best cells", "",
             "| \\|V\\| | levels | skew | ρ_mult | ρ_min | Det-OPT posterior | Det-OPT cost "
             "| RTG cost | saved | saved % |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows[:15]:
        lines.append(f"| {r['nvals']} | {r['levels']} | {r['skew']} | {r['rho_mult']} | {r['bmin']:.3f} | "
                     f"{r['p_det']:.3f} | {r['c_det']:.3f} | {r['c_rtg']:.3f} | **{r['saved']:+.3f}** | "
                     f"{r['saved_rel']:.1%} |")
    lines += ["", "## Marginals — mean `saved` holding one factor", ""]
    # the pipes in |V| have to be escaped or markdown reads them as two extra columns, which is how
    # this table shipped with a 12-column header over 10-column rows
    for key, label in (("nvals", "\\|V\\|"), ("levels", "levels"), ("skew", "prior skew"),
                       ("rho_mult", "ρ_mult")):
        vals = sorted({r[key] for r in rows})
        lines += [f"**by {label}**", "",
                  "| " + label + " | " + " | ".join(str(v) for v in vals) + " |",
                  "|---" * (len(vals) + 1) + "|",
                  "| mean saved | " + " | ".join(
                      f"{sum(r['saved'] for r in rows if r[key] == v) / max(1, sum(1 for r in rows if r[key] == v)):+.3f}"
                      for v in vals) + " |", ""]
    lines += [f"{len(rows)} cells.  Ties (`saved` ≈ 0) are as informative as wins: they say where "
              f"randomization buys nothing, which the paper has to state rather than let a reader find.", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "where_rtg_wins.md").write_text("\n".join(lines), encoding="utf-8")
    # the raw cells, so any later re-analysis (min-entropy collapse, curve fits) costs no MILP time
    import json as _json
    import math as _math
    for r in rows:
        r["h_min"] = -_math.log2(r["bmin"]) if r["bmin"] > 0 else float("inf")
        # `beta` until the 2026-11-11 rename; the row has written `rho` since, so this line raised
        # KeyError after the tables were already on disk — the .md looked fine and the .json was never
        # written at all.  A crash after a partial write is the worst kind: the artifact looks complete.
        r["room"] = (r["rho"] - r["bmin"]) / (1.0 - r["bmin"]) if r["bmin"] < 1 else 0.0
    (OUT / "where_rtg_wins.json").write_text(_json.dumps(rows, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
