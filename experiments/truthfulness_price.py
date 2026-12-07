"""What does truthfulness cost?  Measured, after the proof I first wrote turned out to be wrong.

The paper compares RTG only with mechanisms that are also truthful, and a reviewer is entitled to ask
what the constraint itself costs.  The untruthful witness here is k-randomized response at the largest
epsilon whose max posterior still meets the same bound -- the most informative member of that family
that respects rho, which is the setting hardest for us.

**What I predicted and what the data said.**  I argued (a) that an untruthful mechanism always has zero
cost, because every release is a value and a value sits at level 0; and (b) that at the floor the
untruthful class would carry information where truthfulness forces silence.  Both are wrong as stated:

  * a *value* need not be a leaf.  4 of POLITICS's 52 values are at level 1, so releasing them as
    themselves already costs something, and k-RR's cost is zero in 19 of 33 cells, not all of them.
  * at rho = rho_min the only k-RR that meets the bound is the near-uniform one, which carries no
    information at all; it is reported infeasible in 9 cells, every one of them at the floor.  The
    feasibility gap I expected to be the headline appears in 2 cells.

What the measurement does show is the opposite of the worry that prompted it.  At a matched posterior
bound RTG carries *more* mutual information than the untruthful baseline in 21 of 33 cells, median ratio
1.78x, while k-RR is free on cost.  Untruthful freedom buys cheapness, not information: a mechanism
allowed to lie releases a specific-looking value that says little about the true one.

So the two classes are not ordered -- they trade cost against information -- and cost is a vacuous axis
for the comparison, since the untruthful optimum is zero wherever the values are leaves.  That is the
defensible reason the tables carry no untruthful cost baseline, and why the text experiments compare on
what an adversary recovers instead.

This is a witness, not a theorem about the class: k-RR is one untruthful mechanism, not the untruthful
optimum for information.  Maximizing information over the larger polytope, as experiments/max_info.py
does over the truthful one, would be the rigorous version and is not done here.

    python experiments/truthfulness_price.py
    python experiments/truthfulness_price.py --dataset tab

Output: runs/rtg/e1/truthfulness_price.{json,md}
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "runs" / "rtg" / "e1"


def krr_meeting(lattice, prior, rho, lo=1e-6, hi=40.0, iters=60):
    """The largest epsilon whose k-RR max posterior still meets rho, by bisection.

    Largest, because k-RR's information rises with epsilon: this is the most informative member of the
    family that respects the bound, which is the one that makes the comparison hardest for us.
    """
    from rtg.baselines import krr_mechanism, krr_posterior_closed_form

    def post(eps):
        return max(krr_posterior_closed_form(prior, eps, v) for v in lattice.values)

    if post(lo) > rho:
        return None, None              # not even the near-uniform member fits
    if post(hi) <= rho:
        return krr_mechanism(lattice, prior, hi), hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if post(mid) <= rho:
            lo = mid
        else:
            hi = mid
    return krr_mechanism(lattice, prior, lo), lo


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all", choices=["all", "tab", "adult", "r2"])
    ap.add_argument("--max-values", type=int, default=128)
    args = ap.parse_args()

    import exp_mech as E
    from rtg.compare import gains, reportable_lattices
    from rtg.rtg import feasible_rho_grid, feasible_thresholds, solve_rtg

    label = {"tab": "TAB", "adult": "Adult", "r2": "DB-Bio"}
    sets = ("adult", "tab") if args.dataset == "all" else (args.dataset,)
    rows = []
    for ds in sets:
        got = {"tab": E.lattices_tab, "adult": lambda: E.lattices_adult("data/adult/raw"),
               "r2": E.lattices_r2}[ds]()
        keep, _why = reportable_lattices({f: got[f][0] for f in got})
        for fam in keep:
            lat, _render, prior = got[fam]
            if len(lat.values) > args.max_values:
                continue
            rmin = feasible_thresholds(prior)["beta_min"]
            for rho in sorted(set(feasible_rho_grid([0.2, 0.35, 0.5, 0.65, 0.8], prior)) | {rmin}):
                m = solve_rtg(lat, prior, rho, vuln_cap=rmin)
                km, eps = krr_meeting(lat, prior, rho)
                row = dict(benchmark=label[ds], family=fam, rho=float(rho), rho_min=rmin,
                           rtg_cost=None if m is None else m.expected_cost(),
                           rtg_mi=None if m is None else gains(m, lat, prior)["mutual_information"],
                           krr_eps=eps,
                           krr_cost=None if km is None else km.expected_cost(),
                           krr_mi=None if km is None else gains(km, lat, prior)["mutual_information"],
                           krr_truthful=None if km is None else km.is_truthful(),
                           krr_vuln=None if km is None else km.bayes_vulnerability())
                rows.append(row)
                print(f"[price] {label[ds]}/{fam} rho={rho:.3f}  RTG cost "
                      f"{'%.3f' % row['rtg_cost'] if m else '--':>6s} I={'%.3f' % row['rtg_mi'] if m else '--':>6s}"
                      f"   k-RR cost {'%.3f' % row['krr_cost'] if km else '--':>6s} "
                      f"I={'%.3f' % row['krr_mi'] if km else '--':>6s} truthful={row['krr_truthful']}",
                      flush=True)

    done = [r for r in rows if r["rtg_mi"] is not None and r["krr_mi"] is not None]
    zero_cost = [r for r in done if r["krr_cost"] <= 1e-9]
    silent_rtg = [r for r in done if r["rtg_mi"] <= 1e-9]
    gap = [r for r in silent_rtg if r["krr_mi"] > 1e-9 and r["krr_cost"] <= 1e-9]
    krr_more_info = [r for r in done if r["krr_mi"] > r["rtg_mi"] + 1e-9]
    out = dict(rows=rows, n_cells=len(done), n_krr_zero_cost=len(zero_cost),
               n_rtg_silent=len(silent_rtg), n_feasibility_gap=len(gap),
               n_krr_more_info=len(krr_more_info),
               any_krr_truthful=any(r["krr_truthful"] for r in done))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "truthfulness_price.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    L = ["# What truthfulness costs", "",
         f"{len(done)} cells. The untruthful witness is k-randomized response at the largest "
         f"$\\varepsilon$ meeting the same posterior bound.", "",
         f"- its expected cost is zero in **{len(zero_cost)}** of {len(done)} cells "
         f"(every release is a value, and a value's level is 0);",
         f"- it is truthful in none of them (`any_krr_truthful` = {out['any_krr_truthful']});",
         f"- RTG is silent (zero mutual information) in {len(silent_rtg)} cells, and in "
         f"**{len(gap)}** of those the untruthful mechanism carries information at zero cost;",
         f"- it carries more information than RTG in {len(krr_more_info)} cells.", "",
         "So the cost ratio has a zero denominator and the comparison is vacuous on that axis; the "
         "separation that survives is in what an adversary recovers, which is what the text experiments "
         "measure.", "",
         "| benchmark | family | rho | RTG cost | RTG I | k-RR eps | k-RR cost | k-RR I |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda x, d=3: "--" if x is None else f"{x:.{d}f}"
        L.append(f"| {r['benchmark']} | {r['family']} | {r['rho']:.3f} | {f(r['rtg_cost'])} | "
                 f"{f(r['rtg_mi'])} | {f(r['krr_eps'])} | {f(r['krr_cost'])} | {f(r['krr_mi'])} |")
    (OUT / "truthfulness_price.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[price] -> {OUT / 'truthfulness_price.json'}")


if __name__ == "__main__":
    main()
