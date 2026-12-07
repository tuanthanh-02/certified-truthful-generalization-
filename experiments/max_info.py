"""How much information is there to release at the floor, and how much of it does RTG release?

RTG minimizes expected cost, not information, so "it releases more than every baseline" is a comparison
and not a statement of optimality -- the paper says so.  This measures the gap that admission leaves
open: among *all* truthful mechanisms that sit at the vulnerability floor and meet the posterior bound,
how much mutual information is available, and what fraction of it does the cost-minimizing solution get?

The feasible set is a polytope.  Truthfulness, the row sums, the posterior bound and the floor are all
linear once the mode is fixed: V = rho_min holds exactly when pi(v*) q(r|v*) >= pi(v) q(r|v) at every
node, which is the equality condition in the proof of Theorem 1.  Mutual information, however, is
*convex* in the channel for a fixed prior, so maximizing it is the hard direction and its optimum sits at
a vertex of that polytope.  Two bounds bracket the answer, and both are honest about what they are:

  * a lower bound, by search: random linear objectives over the same polytope land on random vertices
    (scipy's HiGHS returns a basic solution), and I is evaluated at each.  More samples can only raise
    it, so the reported ratio RTG / best-found is an *upper* bound on RTG's true share -- it flatters
    RTG, and the write-up has to say so.
  * an upper bound, analytically: every release obeys max_v P(v|r) <= rho, and a distribution whose
    largest mass is at most rho has entropy at least log2(1/rho), so I = H(V) - H(V|R) <= H(V) -
    log2(1/rho).  This is loose when rho is loose, and it needs no search.

A cell where RTG *is* the best vertex found is the interesting outcome: on that cell, minimizing cost
costs nothing in information.

    python experiments/max_info.py --dataset tab                 # one benchmark
    python experiments/max_info.py --samples 400                 # more vertices per cell

Output: runs/rtg/e1/max_info.{json,md}
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "rtg" / "e1"
MAX_VALUES = 128        # the polytope has one variable per (value, truthful node); beyond this the
                        # vertex search stops being a search and becomes a lottery


def entropy(prior):
    return -sum(p * math.log2(p) for p in prior.values() if p > 0)


def max_posterior(mech, lat, prior):
    """max_r max_v P(v|r), the quantity rho caps."""
    nodes = {r for v in mech.q for r in mech.q[v]}
    worst = 0.0
    for r in nodes:
        j = {v: prior[v] * mech.q[v].get(r, 0.0) for v in lat.values}
        z = sum(j.values())
        if z > 0:
            worst = max(worst, max(j.values()) / z)
    return worst


def mech_from_vector(lat, prior, pairs, x, name):
    from rtg.rtg import Mechanism

    q = {v: {} for v in lat.values}
    for k, (v, r) in enumerate(pairs):
        if x[k] > 1e-12:
            q[v][r] = float(x[k])
    for v in lat.values:                       # renormalise away solver dust
        s = sum(q[v].values())
        if s <= 0:
            q[v] = {lat.top: 1.0}
        else:
            q[v] = {r: p / s for r, p in q[v].items()}
    return Mechanism(lattice=lat, prior=prior, q=q, name=name)


def vector_of(mech, lat, prior, rho, cap):
    """RTG's solution as a point of the same polytope, so the ascent can start from it."""
    import numpy as np

    from rtg.rtg import build_lp_vuln

    lp = build_lp_vuln(lat, prior, rho, cap)
    x = np.zeros(lp.c.shape[0])
    for k, (v, r) in enumerate(lp.pairs):
        x[k] = mech.q.get(v, {}).get(r, 0.0)
    return x


def _solve(lp, c, time_limit):
    from scipy.optimize import linprog

    res = linprog(c, A_ub=lp.A_ub if lp.A_ub.shape[0] else None,
                  b_ub=lp.b_ub if lp.A_ub.shape[0] else None,
                  A_eq=lp.A_eq, b_eq=lp.b_eq, bounds=(0, None), method="highs",
                  options={"time_limit": time_limit})
    return res.x if res.success else None


def _grad(lat, prior, pairs, x):
    """dI/dq(r|v) = pi(v) log2( q(r|v) / P(r) ), over the pair block."""
    import numpy as np

    pr = {}
    for k, (v, r) in enumerate(pairs):
        pr[r] = pr.get(r, 0.0) + prior[v] * x[k]
    g = np.zeros(len(pairs))
    for k, (v, r) in enumerate(pairs):
        num, den = max(x[k], 1e-12), max(pr.get(r, 0.0), 1e-12)
        g[k] = prior[v] * math.log2(num / den)
    return g


def search_cell(lat, prior, rho, cap, starts, seed, time_limit, rtg_x=None, rounds=25):
    """Best I found, by linearized ascent from several starts.

    Mutual information is convex, so maximizing it is not an LP; but replacing I by its tangent at the
    current point and solving *that* LP lands on a vertex with at least as much I, and iterating
    converges in a few steps.  This is ordinary convex maximization by successive linearization, and it
    is far stronger than sampling vertices with random objectives -- which, on Adult, returned vertices
    *worse* than RTG's solution and so measured the sampler rather than the polytope.
    """
    import numpy as np

    from rtg.compare import gains
    from rtg.rtg import build_lp_vuln

    lp = build_lp_vuln(lat, prior, rho, cap)
    n, npair = lp.c.shape[0], len(lp.pairs)
    rng = np.random.default_rng(seed)

    def value(x):
        return gains(mech_from_vector(lat, prior, lp.pairs, x, "v"), lat, prior)["mutual_information"]

    seeds = []
    if rtg_x is not None:
        seeds.append(rtg_x)                       # RTG's own solution is one of the starts
    for _ in range(starts):
        c = np.zeros(n)
        c[:npair] = rng.normal(size=npair)
        x = _solve(lp, c, time_limit)
        if x is not None:
            seeds.append(x)

    best, best_x, climbed = -1.0, None, 0
    for x in seeds:
        cur = value(x)
        for _ in range(rounds):
            c = np.zeros(n)
            c[:npair] = -_grad(lat, prior, lp.pairs, x)      # linprog minimizes
            nxt = _solve(lp, c, time_limit)
            if nxt is None:
                break
            val = value(nxt)
            if val <= cur + 1e-9:
                break
            x, cur = nxt, val
        climbed += 1
        if cur > best:
            best, best_x = cur, x
    return best, best_x, climbed


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all", choices=["all", "tab", "adult", "r2"])
    ap.add_argument("--samples", type=int, default=24, help="random starts per cell, besides RTG's own")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--max-values", type=int, default=MAX_VALUES)
    args = ap.parse_args()

    import exp_mech as E
    from rtg.compare import gains, reportable_lattices
    from rtg.rtg import feasible_rho_grid, feasible_thresholds, solve_rtg

    label = {"tab": "TAB", "adult": "Adult", "r2": "DB-Bio"}
    sets = ("tab", "adult", "r2") if args.dataset == "all" else (args.dataset,)
    rows, skipped = [], []
    for ds in sets:
        got = {"tab": E.lattices_tab, "adult": lambda: E.lattices_adult("data/adult/raw"),
               "r2": E.lattices_r2}[ds]()
        keep, _why = reportable_lattices({f: got[f][0] for f in got})
        for fam in keep:
            lat, _render, prior = got[fam]
            if len(lat.values) > args.max_values:
                skipped.append((label[ds], fam, f"{len(lat.values)} values"))
                continue
            rmin = feasible_thresholds(prior)["beta_min"]
            H = entropy(prior)
            for rho in feasible_rho_grid([0.2, 0.35, 0.5, 0.65, 0.8], prior):
                m = solve_rtg(lat, prior, rho, vuln_cap=rmin)
                if m is None:
                    continue
                mi_rtg = gains(m, lat, prior)["mutual_information"]
                if mi_rtg <= 1e-9:
                    continue                       # a silent cell: Theorem 2 already explains it
                best, bx, seen = search_cell(lat, prior, rho, rmin, args.samples, args.seed,
                                             args.time_limit, rtg_x=vector_of(m, lat, prior, rho, rmin))
                # what the extra information costs: the same polytope, a different point in it
                lp = __import__("rtg.rtg", fromlist=["build_lp_vuln"]).build_lp_vuln(lat, prior, rho, rmin)
                bm = mech_from_vector(lat, prior, lp.pairs, bx, "best")
                ub = max(0.0, H - math.log2(1.0 / rho)) if rho > 0 else H
                rows.append(dict(benchmark=label[ds], family=fam, rho=float(rho), entropy=H,
                                 rho_min=rmin, mi_rtg=mi_rtg, mi_best=best, vertices=seen,
                                 upper_bound=ub,
                                 cost_rtg=m.expected_cost(), cost_best=bm.expected_cost(),
                                 post_rtg=max_posterior(m, lat, prior),
                                 post_best=max_posterior(bm, lat, prior),
                                 share=None if best <= 0 else min(1.0, mi_rtg / best)))
                print(f"[maxinfo] {label[ds]}/{fam} rho={rho:.3f}  RTG {mi_rtg:.4f} (cost "
                      f"{m.expected_cost():.3f})  best of {seen} climbs {best:.4f} (cost "
                      f"{bm.expected_cost():.3f})", flush=True)

    beat = [r for r in rows if r["mi_best"] > r["mi_rtg"] + 1e-9]
    ties = [r for r in rows if r not in beat]
    worst = min((r["share"] for r in rows if r["share"] is not None), default=None)
    out = dict(cells=len(rows), samples=args.samples, beaten=len(beat), tied=len(ties),
               worst_share=worst, rows=rows, skipped=skipped)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "max_info.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    L = ["# Is the cheapest mechanism at the floor also the most informative?", "",
         f"{len(rows)} cells where RTG is at the floor and releases information. For each, "
         f"{args.samples} random linear objectives over the same polytope give {args.samples} of its "
         "vertices, and the most informative one is reported. Mutual information is convex in the "
         "channel, so its maximum over the polytope is at a vertex; a search finds a **lower** bound "
         "on that maximum, which means the share column **flatters RTG** and should be read as an "
         "upper bound on its true share. The analytic bound needs no search: "
         "I <= H(V) - log2(1/rho).", "",
         "Both mechanisms sit in the same polytope, so both are truthful, both are at the floor and "
         "both meet rho; they differ only in which point of it they are. The cost columns are what the "
         "extra information is bought with.", "",
         "| benchmark | family | rho | RTG: I | cost | best found: I | cost | max posterior | share |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sh = "—" if r["share"] is None else f"{100 * r['share']:.1f}%"
        L.append(f"| {r['benchmark']} | {r['family']} | {r['rho']:.3f} | {r['mi_rtg']:.4f} | "
                 f"{r['cost_rtg']:.3f} | {r['mi_best']:.4f} | {r['cost_best']:.3f} | "
                 f"{r['post_rtg']:.3f} → {r['post_best']:.3f} | {sh} |")
    L += ["", f"RTG is the most informative vertex found in **{len(ties)} of {len(rows)}** cells; in the "
              f"other {len(beat)} a vertex found more."]
    if worst is not None:
        L.append(f"Its lowest share of the best found is **{100 * worst:.1f}%**.")
    if skipped:
        L += ["", "Left out, too large for the vertex search to cover meaningfully:", ""] + \
             [f"- {b}/{f}: {why}" for b, f, why in skipped]
    (OUT / "max_info.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-4:]))
    print(f"\n[maxinfo] → {OUT / 'max_info.md'}")


if __name__ == "__main__":
    main()
