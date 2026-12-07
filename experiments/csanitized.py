"""C-sanitized on our lattices: what a published formal model gives, and what it leaves open.

\\citet{sanchez2015csanitized} is the one prior privacy model stated for the objects this paper works
on -- documents sanitized by generalization, with a formal bound.  It asks that no released term
disclose more than a set number of bits about the value it replaces, measured as pointwise mutual
information.  On a generalization lattice that criterion has a closed form (rtg/baselines.py): for a
truthful ``r``, PMI(v; r) = -log2 P(r), independent of ``v``.  So the model is a *mass* threshold:
release the most specific ancestor whose prior mass is at least 2**-alpha.

Two questions, neither assumed:

  1. **Does its own bound bound the posterior?**  A node can hold most of the prior mass and still be
     dominated by one value, so meeting an information-content threshold need not keep any adversary's
     posterior down.  Measured per alpha step.
  2. **At our bound, what does it cost?**  C-sanitized is deterministic, so Theorem 1 says it cannot sit
     at the vulnerability floor unless it releases the root everywhere.  Comparing it with RTG at a
     matched rho turns that theorem into a number on published prior work rather than on Det-OPT, which
     is ours.

Cheapest-setting selection is in C-sanitized's favour: it is given the best alpha for each rho rather
than the alpha its authors suggest, so the cost gap reported here is the smallest one available to it.

    python experiments/csanitized.py                      # Adult and TAB
    python experiments/csanitized.py --dataset tab

Output: runs/rtg/e1/csanitized.{json,md}
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "runs" / "rtg" / "e1"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all", choices=["all", "tab", "adult", "r2"])
    ap.add_argument("--max-values", type=int, default=128)
    args = ap.parse_args()

    import exp_mech as E
    from rtg.baselines import (csanitized_for_posterior, csanitized_mechanism,
                               csanitized_thresholds, worst_posterior)
    from rtg.compare import reportable_lattices
    from rtg.rtg import feasible_rho_grid, feasible_thresholds, solve_rtg

    label = {"tab": "TAB", "adult": "Adult", "r2": "DB-Bio"}
    sets = ("adult", "tab") if args.dataset == "all" else (args.dataset,)
    sweep, matched = [], []
    for ds in sets:
        got = {"tab": E.lattices_tab, "adult": lambda: E.lattices_adult("data/adult/raw"),
               "r2": E.lattices_r2}[ds]()
        keep, _why = reportable_lattices({f: got[f][0] for f in got})
        for fam in keep:
            lat, _render, prior = got[fam]
            if len(lat.values) > args.max_values:
                continue
            rmin = feasible_thresholds(prior)["beta_min"]

            # 1. its own threshold, swept over the steps where the mechanism can change
            for alpha in csanitized_thresholds(lat, prior):
                m = csanitized_mechanism(lat, prior, alpha)
                post = worst_posterior(m)
                sweep.append(dict(benchmark=label[ds], family=fam, alpha=float(alpha),
                                  cost=m.expected_cost(), posterior=post, rho_min=rmin,
                                  releases_only_top=all(
                                      next(iter(m.q[v])) == lat.top for v in lat.values),
                                  posterior_above_prior=bool(post > rmin + 1e-12)))

            # 2. our bound, at the same grid the rest of the paper uses.
            # RTG is solved TWICE and the two are never mixed.  C-sanitized carries one constraint, the
            # posterior bound, so the like-for-like comparison is RTG under that same constraint alone;
            # charging RTG with the vulnerability floor as well made C-sanitized look cheaper on
            # Adult/education at rho=0.8 (1.016 against 1.783) when it was simply solving an easier
            # problem.  The floor solution is reported in its own column, for the separation of
            # Theorem 1, which is a statement about what a deterministic mechanism can do AT the floor.
            # rho_min itself must be in the sweep.  The grid [0.2 ... 0.8] never lands on it, so the
            # first run of this file reported "at the floor (0 cells)" -- the one place Theorem 1 makes
            # a prediction about a deterministic mechanism, measured on nothing at all.
            grid = sorted(set(feasible_rho_grid([0.2, 0.35, 0.5, 0.65, 0.8], prior)) | {rmin})
            for rho in grid:
                cm, alpha = csanitized_for_posterior(lat, prior, rho)
                same = solve_rtg(lat, prior, rho)                      # same constraint as C-sanitized
                floor = solve_rtg(lat, prior, rho, vuln_cap=rmin)      # and at the floor as well
                row = dict(benchmark=label[ds], family=fam, rho=float(rho), rho_min=rmin,
                           csan_feasible=cm is not None,
                           csan_alpha=None if cm is None else float(alpha),
                           csan_cost=None if cm is None else cm.expected_cost(),
                           csan_only_top=None if cm is None else all(
                               next(iter(cm.q[v])) == lat.top for v in lat.values),
                           rtg_cost=None if same is None else same.expected_cost(),
                           rtg_status=None if same is None else same.status,
                           rtg_floor_cost=None if floor is None else floor.expected_cost(),
                           rtg_floor_status=None if floor is None else floor.status)
                matched.append(row)
                print(f"[csan] {label[ds]}/{fam} rho={rho:.3f}  C-sanitized "
                      f"{'cost %.3f' % row['csan_cost'] if cm is not None else 'infeasible':>14s}"
                      f"  RTG(same bound) {'%.3f' % row['rtg_cost'] if same is not None else '--':>8s}"
                      f"  RTG(at floor) {'%.3f' % row['rtg_floor_cost'] if floor is not None else '--':>8s}",
                      flush=True)

    # headline counts, so the prose cannot overstate them
    above = [s for s in sweep if s["posterior_above_prior"] and not s["releases_only_top"]]
    cmp_rows = [m for m in matched if m["csan_cost"] is not None and m["rtg_cost"] is not None]
    rtg_cheaper = [m for m in cmp_rows if m["rtg_cost"] < m["csan_cost"] - 1e-9]
    at_floor = [m for m in matched if abs(m["rho"] - m["rho_min"]) < 1e-12]
    floor_only_top = [m for m in at_floor if m["csan_only_top"]]
    out = dict(sweep=sweep, matched=matched,
               n_sweep=len(sweep), n_above_prior=len(above),
               n_matched=len(cmp_rows), n_rtg_cheaper=len(rtg_cheaper),
               n_csan_infeasible=sum(1 for m in matched if not m["csan_feasible"]),
               n_at_floor=len(at_floor), n_floor_only_top=len(floor_only_top),
               median_cost_ratio=None if not cmp_rows else sorted(
                   m["csan_cost"] / m["rtg_cost"] for m in cmp_rows if m["rtg_cost"] > 0)[len(
                       [m for m in cmp_rows if m["rtg_cost"] > 0]) // 2])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "csanitized.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    L = ["# C-sanitized on our lattices", "",
         f"{len(sweep)} (benchmark, family, alpha) settings; {len(cmp_rows)} cells where both "
         f"C-sanitized and RTG meet the same posterior bound.", "",
         "## Does an information-content bound bound the posterior?", "",
         f"In **{len(above)}** of {len(sweep)} settings C-sanitized meets its own threshold while "
         f"leaving a posterior above the prior's largest mass, without releasing only the root.", "",
         "## At a matched posterior bound", "",
         f"RTG is cheaper in **{len(rtg_cheaper)}** of {len(cmp_rows)} cells"
         + (f", median cost ratio {out['median_cost_ratio']:.2f}x." if out["median_cost_ratio"] else "."),
         f"C-sanitized has no feasible setting in {out['n_csan_infeasible']} cells.",
         f"At the floor itself ({len(at_floor)} cells) it releases only the root in "
         f"{len(floor_only_top)}, which is what Theorem 1 predicts of a deterministic mechanism.", "",
         "RTG under the same single constraint is cheaper by \\cref{cor:gap}, so the gap is the only "
         "informative part of that column; the floor column is where \\cref{thm:floor} bites.", "",
         "| benchmark | family | rho | C-sanitized alpha | C-sanitized cost | RTG cost (same bound) |"
         " RTG cost (at floor) |",
         "|---|---|---|---|---|---|---|"]
    for m in matched:
        L.append(f"| {m['benchmark']} | {m['family']} | {m['rho']:.3f} | "
                 + (f"{m['csan_alpha']:.3f}" if m["csan_alpha"] is not None else "--") + " | "
                 + (f"{m['csan_cost']:.3f}" if m["csan_cost"] is not None else "infeasible") + " | "
                 + (f"{m['rtg_cost']:.3f}" if m["rtg_cost"] is not None else "--") + " | "
                 + (f"{m['rtg_floor_cost']:.3f}" if m["rtg_floor_cost"] is not None else "--") + " |")
    (OUT / "csanitized.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[csan] -> {OUT / 'csanitized.json'}")


if __name__ == "__main__":
    main()
